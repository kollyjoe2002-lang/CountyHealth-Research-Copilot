"""Offline scientific integration checks. Synthetic SQL only; no live warehouse."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from ai.constraint_contract import ConstraintViolation
from ai.evidence_integrity import inspect_item
from ai.scientific_integration import review_observations

FILENAME = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_BURDEN_CVD_IHD_2019_BOTH_Y2026M03D18.CSV"
BASE = dict(fips="55079", year=2019, cause_id=493, location_id=3686,
            yll_rate=811.322641379812, lower=388.090384178514, upper=1197.8456444112)
RAW = dict(source_file=FILENAME, location_id=3686, cause_name="Ischemic heart disease",
           sex_name="Both", race_name="Total", age_group_id=38,
           age_name="20 plus, age standardized", measure_id=4,
           measure_name="YLLs (Years of Life Lost)", metric_id=3, metric_name="Rate",
           value=BASE["yll_rate"], lower=BASE["lower"], upper=BASE["upper"])


def snapshot(**overrides):
    row = {**BASE, **{"scientific_" + k: v for k, v in RAW.items()}, **overrides}
    return SimpleNamespace(source_function="get_county_cause_record",
                           parameters={k: row[k] for k in ("fips", "year", "cause_id")},
                           data=pd.DataFrame([row]))


class ScientificDiagnostics(unittest.TestCase):
    def test_snapshot_uses_registry_and_coverage_without_authorizing(self):
        result = dict(inspect_item(snapshot()))
        self.assertEqual(result["scientific_registry_review"], "published_sample_corroborated; diagnostic only")
        self.assertEqual(result["source_file"], FILENAME)
        self.assertIn("exact declared singleton only", result["source_coverage"])
        self.assertIn("source-reported scale", result["source_measure"])
        self.assertNotIn("per 100", str(result))

    def test_snapshot_mismatch_fails_closed(self):
        for key, value in (("scientific_value", 1), ("scientific_lower", 1),
                           ("scientific_upper", 1), ("scientific_location_id", 99),
                           ("scientific_sex_name", "Female"), ("scientific_race_name", "Other"),
                           ("scientific_age_group_id", 99), ("scientific_measure_id", 5),
                           ("scientific_metric_id", 2), ("scientific_source_file", None),
                           ("scientific_source_file", FILENAME.replace("2019_BOTH", "2018_BOTH")),
                           ("scientific_source_file", FILENAME.replace("BURDEN_", "PAF_")),
                           ("scientific_cause_name", "Stroke")):
            with self.subTest(key=key, value=value), self.assertRaises(ConstraintViolation):
                inspect_item(snapshot(**{key:value}))

    def test_incomplete_and_duplicate_projection(self):
        for frame in (snapshot().data.drop(columns=["scientific_upper"]),
                      pd.concat([snapshot().data]*2, ignore_index=True)):
            item = snapshot()
            item.data = frame
            with self.assertRaises(ConstraintViolation):
                inspect_item(item)

    def test_unreviewed_cause_remains_on_legacy_scale(self):
        item = snapshot(cause_id=494, scientific_cause_name="Stroke",
                        scientific_source_file=FILENAME.replace("CVD_IHD", "CVD_STROKE"))
        result = dict(inspect_item(item))
        self.assertIn("unreviewed identity", result["scientific_registry_review"])
        self.assertEqual(result["source_coverage"], "not established")

    def test_known_short_partition_blocks(self):
        item = snapshot(year=2000, scientific_source_file=FILENAME.replace("CVD_IHD_2019", "ALL_CAUSES_2000"))
        with self.assertRaises(ConstraintViolation):
            inspect_item(item)

    def test_unprojected_legacy_not_certified(self):
        item = snapshot()
        item.data = pd.DataFrame([BASE])
        self.assertEqual(dict(inspect_item(item))["source_coverage"], "not established")

    def test_trend_gaps_reported(self):
        item = SimpleNamespace(source_function="get_cause_trend",
                parameters={"first_year":2017, "last_year":2019},
                data=pd.DataFrame({"year":[2017,2018,2019],"yll_rate":[1,None,2]}))
        self.assertEqual(review_observations(item)["missing_estimate_years"], "2018")
        self.assertIn("not certified", review_observations(item)["source_coverage"])

    def test_ranking_denominator_not_a_scope_certificate(self):
        item = SimpleNamespace(source_function="get_county_ranking", parameters={},
                      data=pd.DataFrame({"counties_with_estimate":[3124,3124]}))
        result = review_observations(item)
        self.assertEqual(result["warehouse_rank_denominator"], "3124")
        self.assertIn("not certified", result["source_coverage"])

    def test_all_other_routes_explicitly_unverified(self):
        for fn in ("get_bmi_summary", "get_top_causes", "get_long_term_change",
                   "get_county_disparity_ranking", "get_places_ihme_demographic_disparity_context",
                   "get_places_ihme_rurality_comparison", "get_places_county_measure_trend",
                   "get_places_ihme_county_trend_context"):
            with self.subTest(route=fn):
                result = review_observations(SimpleNamespace(source_function=fn, data=pd.DataFrame(), parameters={}))
                self.assertIn("unverified", result["source_lineage"])
                self.assertTrue("not certified" in result["source_coverage"] or "not established" in result["source_coverage"])


class ExecutionIntegration(unittest.TestCase):
    def test_actual_read_only_query_and_duplicate_detection(self):
        import duckdb
        from app import data_access
        with duckdb.connect(":memory:") as db:
            db.execute("CREATE SCHEMA analytics; CREATE SCHEMA ihme")
            db.execute("""CREATE TABLE analytics.vw_county_rankings_display(
                location_id INT, location_name VARCHAR, fips VARCHAR, year INT, cause_id INT,
                cause_name VARCHAR, yll_rate DOUBLE, lower DOUBLE, upper DOUBLE,
                county_cause_rank INT, national_county_rank INT, national_display_order INT,
                counties_with_estimate INT, burden_percentile DOUBLE)""")
            db.execute("INSERT INTO analytics.vw_county_rankings_display VALUES (3686,'Milwaukee','55079',2019,493,'Ischemic heart disease',?,?,?,?,?,?,?,?)",
                       [BASE["yll_rate"], BASE["lower"], BASE["upper"],1,1505,1505,3124,50])
            db.execute("""CREATE TABLE ihme.burden(location_id INT, fips VARCHAR, year INT,
                cause_id INT, cause_name VARCHAR, sex_name VARCHAR, race_name VARCHAR,
                age_group_id INT, age_name VARCHAR, measure_id INT, measure_name VARCHAR,
                metric_id INT, metric_name VARCHAR, val DOUBLE, lower DOUBLE, upper DOUBLE, source_file VARCHAR)""")
            vals = [3686,"55079",2019,493,RAW["cause_name"],RAW["sex_name"],RAW["race_name"],
                    38,RAW["age_name"],4,RAW["measure_name"],3,RAW["metric_name"],
                    RAW["value"],RAW["lower"],RAW["upper"],FILENAME]
            sql = "INSERT INTO ihme.burden VALUES (" + ",".join(["?"]*len(vals)) + ")"
            db.execute(sql, vals)
            wrong = vals.copy(); wrong[5] = "Female"; db.execute(sql, wrong)
            with patch.object(data_access, "run_query", side_effect=lambda q,p: db.execute(q,p).fetchdf()):
                item = snapshot()
                item.data = data_access.get_county_cause_record.__wrapped__("55079",2019,493)
                self.assertEqual(dict(inspect_item(item))["source_file"], FILENAME)
                db.execute(sql, vals)
                item.data = data_access.get_county_cause_record.__wrapped__("55079",2019,493)
                with self.assertRaises(ConstraintViolation):
                    inspect_item(item)
                db.execute("DELETE FROM ihme.burden")
                item.data = data_access.get_county_cause_record.__wrapped__("55079",2019,493)
                with self.assertRaises(ConstraintViolation):
                    inspect_item(item)

    def test_receipt_and_markdown_word_bind_metadata(self):
        from scripts.utilities.check_evidence_integrity import CASES, resolved
        from ai.executor import execute_plan
        from ai.evidence_integrity import verify_receipt
        from ai.report_writer import write_research_report, report_to_markdown
        from ai.exporter import build_docx_document
        # Use the existing resolved-stroke fixture, then supply a real projected
        # row for an unreviewed cause. It must not get a new scientific label.
        plan = resolved(CASES[0])
        row = snapshot(cause_id=494, scientific_cause_name="Stroke",
                       scientific_source_file=FILENAME.replace("CVD_IHD", "CVD_STROKE")).data
        row = row.assign(cause_name="Stroke", location_name="Milwaukee County",
                         county_cause_rank=1, national_county_rank=1505,
                         national_display_order=1505, counties_with_estimate=3124, burden_percentile=50.)
        with patch.dict("ai.executor.APPROVED_FUNCTIONS", {"get_county_cause_record": lambda **p: row}):
            bundle = execute_plan(plan)
        verify_receipt(bundle, plan, required=True)
        report = write_research_report(bundle)
        message = "unreviewed identity; no unit or attribution upgrade"
        self.assertIn(message, report_to_markdown(report))
        self.assertIn(message, "\n".join(p.text for p in build_docx_document(report).paragraphs))
        bundle.items[0].data.loc[0, "scientific_value"] = 1
        with self.assertRaises(ConstraintViolation):
            verify_receipt(bundle, required=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
