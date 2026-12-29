"""Offline synthetic presentation and fail-closed regression tests."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from ai.scientific_presentation import (
    STUDY_SCOPE, MEASURE_SCOPE, SAMPLE_SCOPE, FIGURE_SCOPE, RANK_SCOPE,
    AUDIT_SHA256, BMI_SCOPE, item_notes, ranking_metadata, rank_note,
    projected_interval_issue, ihme_csv,
)
from ai.scientific_provenance import IHME_PROVENANCE, validate_scientific_language
from ai.formatter import format_evidence_table
from ai.models import AnalysisIntent as I, EvidenceBundle, EvidenceItem, ResearchQuestion


def ranking():
    return pd.DataFrame(dict(
        fips=["04012", "04027", "55079"], location_name=["La Paz", "Yuma", "Milwaukee"],
        cause_id=[493]*3, cause_name=["Ischemic heart disease"]*3, year=[2019]*3,
        yll_rate=[10.,10.,5.], lower=[8.,8.,4.], upper=[12.,12.,6.],
        national_county_rank=[1,1,3], national_display_order=[1,2,3],
        counties_with_estimate=[3]*3, burden_percentile=[100.,100.,0.],
    ))


def item(fn="get_county_ranking", frame=None):
    return EvidenceItem("test", "County record ranking", ranking() if frame is None else frame,
                        fn, {"cause_id":493,"year":2019})


def bundle():
    return EvidenceBundle(ResearchQuestion("Rank counties by ischemic heart disease"),
                          I.COUNTY_RANKING, [item()],
                          context={"evidence_domain":"IHME","cause_name":"Ischemic heart disease","year":2019})


class Presentation(unittest.TestCase):
    def test_scopes_distinguish_method_from_result(self):
        self.assertIn("non-optimal BMI", STUDY_SCOPE)
        self.assertIn("not total disease YLLs", STUDY_SCOPE)
        self.assertIn("remain unverified for the current result", MEASURE_SCOPE)
        self.assertIn("46 source records", SAMPLE_SCOPE)
        self.assertIn("did not certify all records", SAMPLE_SCOPE)
        for note in (IHME_PROVENANCE, FIGURE_SCOPE, RANK_SCOPE, BMI_SCOPE):
            validate_scientific_language(note)

    def test_county_record_ties_not_display_order(self):
        df = ranking()
        meta = ranking_metadata(df)
        self.assertEqual(meta["warehouse_rank_denominator"], "3")
        self.assertIn("competition ranks rechecked", meta["rank_coverage"])
        self.assertNotIn("3124", str(meta))
        table = format_evidence_table("get_county_ranking", df)
        self.assertEqual(table["Competition rank"].tolist(), ["1", "1", "3"])
        self.assertNotIn("Rank", table)
        self.assertEqual(df.national_display_order.tolist(), [1,2,3])

    def test_legacy_display_order_not_rank(self):
        table = format_evidence_table("get_county_ranking",
                                      ranking().drop(columns="national_county_rank"))
        self.assertIn("Display order (not rank)", table)

    def test_rank_note_filtered_and_missing(self):
        self.assertIn("returned subset", rank_note(ranking().iloc[:2]))
        self.assertIn("3 county records", rank_note(ranking().iloc[:2]))
        self.assertIn("not established", rank_note(ranking().drop(columns="counties_with_estimate")))
        self.assertIn("rank not projected", rank_note(ranking().drop(columns="national_county_rank")))
        self.assertIn("fields incomplete", rank_note(ranking().drop(columns="national_display_order")))
        self.assertIn("snapshot", rank_note(ranking().iloc[:1], snapshot=True))

    def test_rank_invalid_rejected(self):
        for frame in (
            ranking().assign(counties_with_estimate=[3,3,4]),
            ranking().assign(counties_with_estimate=[0,0,0]),
            ranking().assign(counties_with_estimate=[True]*3),
            ranking().assign(national_county_rank=[1,2,3]),
            ranking().assign(national_display_order=[2,1,3]),
            ranking().assign(national_county_rank=[1,1,4]),
            ranking().assign(fips=["04012","04012","55079"]),
            ranking().assign(yll_rate=["10","10","5"]),
        ):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                ranking_metadata(frame)

    def test_note_routing_not_ihme_for_places_or_withheld(self):
        self.assertEqual(item_notes(item("get_places_county_measure_trend")), ())
        self.assertEqual(item_notes(replace(item(), withheld=object())), ())
        self.assertEqual(item_notes(item("get_bmi_summary")), (BMI_SCOPE,))
        self.assertIn(STUDY_SCOPE, item_notes(item("get_places_ihme_county_trend_context")))

    def test_csv_scope_round_trip_and_no_mutation(self):
        df = ranking()
        before = df.copy(deep=True)
        out = pd.read_csv(BytesIO(ihme_csv(df)), dtype={"fips":str})
        pd.testing.assert_frame_equal(df, before)
        pd.testing.assert_frame_equal(out.drop(columns="epicounty_scientific_scope"), before)
        self.assertTrue(out.epicounty_scientific_scope.str.contains("not total disease YLLs").all())
        with self.assertRaises(ValueError):
            ihme_csv(out)

    def test_signed_and_incomplete_intervals_withheld(self):
        cols = ("yll_rate","lower","upper")
        for bad in (ranking().assign(lower=-1.), ranking().assign(upper=1.),
                    ranking().assign(lower=float("nan")), ranking().drop(columns="upper"),
                    ranking().assign(lower="0")):
            copy = bad.copy(deep=True)
            self.assertIsNotNone(projected_interval_issue(bad,cols))
            pd.testing.assert_frame_equal(bad,copy)
        self.assertIsNone(projected_interval_issue(ranking(),cols))
        self.assertIsNone(projected_interval_issue(pd.DataFrame([{c:None for c in cols}]),cols))
        self.assertIsNone(projected_interval_issue(ranking().drop(columns=["lower","upper"]),cols))

    def test_real_report_docx_markdown_and_png_paths(self):
        from ai.report_writer import write_research_report, report_to_markdown
        from ai.exporter import build_docx_document
        from ai.figures import build_evidence_figure, export_evidence_figure_png
        from matplotlib import pyplot as plt
        b = bundle()
        report = write_research_report(b)
        md = report_to_markdown(report)
        doc = build_docx_document(report)
        paragraphs = "\n".join(p.text for p in doc.paragraphs)
        for output in (md,paragraphs):
            self.assertIn(STUDY_SCOPE,output)
            self.assertIn(MEASURE_SCOPE,output)
            self.assertIn("3 county records",output)
            self.assertIn("ties possible",output)
            self.assertNotIn("ranked first nationally",output)
        figure = build_evidence_figure(b)
        try:
            notes = "\n".join(t.get_text() for t in figure.texts)
            self.assertIn(FIGURE_SCOPE,notes)
            self.assertIn("3 county records",notes)
            self.assertIn("source scale",figure.axes[0].get_xlabel())
        finally:
            plt.close(figure)
        self.assertTrue(export_evidence_figure_png(b).startswith(b"\x89PNG"))

    def test_verified_receipt_contains_audit_context_and_detects_tamper(self):
        from scripts.utilities.check_evidence_integrity import CASES, resolved
        from ai.executor import execute_plan
        from ai.evidence_integrity import verify_receipt
        from ai.constraint_contract import ConstraintViolation
        from ai.report_writer import write_research_report, report_to_markdown
        plan = resolved(CASES[5])
        frame = ranking().assign(cause_id=494,cause_name="Stroke")
        with patch.dict("ai.executor.APPROVED_FUNCTIONS", {"get_county_ranking":lambda **p:frame.copy()}):
            b = execute_plan(plan)
        verify_receipt(b,plan,required=True)
        self.assertIn(AUDIT_SHA256, "\n".join(b.receipt.lines()))
        self.assertIn("historical", "\n".join(b.receipt.lines()).lower())
        self.assertIn("3 county records",report_to_markdown(write_research_report(b)))
        b.items[0].data.loc[1,"national_county_rank"]=2
        with self.assertRaises(ConstraintViolation):
            verify_receipt(b,required=True)

    def test_disparity_and_cross_source_signed_bounds_block(self):
        from ai.scientific_integration import review_observations
        from ai.constraint_contract import ConstraintViolation
        for fn, columns in (
            ("get_county_disparity_ranking",("group_a_value","group_a_lower","group_a_upper")),
            ("get_places_ihme_county_trend_context",("ihme_yll_rate","ihme_yll_lower","ihme_yll_upper")),
            ("get_places_ihme_demographic_disparity_context",("group_a_yll_rate","group_a_yll_lower","group_a_yll_upper")),
        ):
            with self.subTest(fn=fn), self.assertRaises(ConstraintViolation):
                review_observations(SimpleNamespace(source_function=fn, parameters={},
                    data=pd.DataFrame([dict(zip(columns,(1.,-1.,2.)))])))


    def test_cross_source_projection_contract(self):
        from ai.scientific_integration import review_observations
        from ai.constraint_contract import ConstraintViolation
        from ai.scientific_safety import INTERVAL_WARNING
        columns = ("ihme_yll_rate", "ihme_yll_lower", "ihme_yll_upper")
        valid = pd.DataFrame([(12., 11., 13.), (None, None, None)], columns=columns)
        def review(frame):
            return review_observations(SimpleNamespace(
                source_function="get_places_ihme_county_trend_context",
                parameters={}, data=frame))
        before = valid.copy(deep=True)
        self.assertIn("comparability not certified", review(valid)["source_coverage"])
        pd.testing.assert_frame_equal(valid, before)
        invalid = [
            valid.assign(ihme_yll_lower=-1.),
            valid.assign(ihme_yll_upper=1.),
            valid.assign(ihme_yll_lower=float("nan")),
            valid.assign(ihme_yll_lower=float("inf")),
            valid.assign(ihme_yll_lower="11"),
            valid.assign(ihme_yll_lower=True),
            valid.drop(columns="ihme_yll_upper"),
            valid.drop(columns=["ihme_yll_lower", "ihme_yll_upper"]),
            valid.rename(columns={"ihme_yll_lower": "ihme_lower", "ihme_yll_upper": "ihme_upper"}),
            pd.concat([valid, valid[["ihme_yll_lower"]]], axis=1),
            valid.assign(ihme_lower=-1.),
        ]
        for frame in invalid:
            with self.subTest(frame=frame):
                with self.assertRaises(ConstraintViolation) as cm:
                    review(frame)
                self.assertIn(INTERVAL_WARNING, str(cm.exception))

    def test_actual_cross_source_route_requires_valid_intervals_before_receipt(self):
        # The real data-access merge/rename and executor are under test.
        # Only the two upstream source query results are synthetic.
        from app import data_access
        from ai.executor import execute_plan
        from ai.evidence_integrity import verify_receipt
        from ai.constraint_contract import ConstraintViolation
        from ai.scientific_safety import INTERVAL_WARNING
        from scripts.utilities.check_evidence_integrity import CASES, resolved
        places = pd.DataFrame([dict(measurement_year=2019, fips="55079",
            geography_name="Milwaukee", measure_id="STROKE", measure_name="Stroke",
            unit="%", release_year=2020, age_adjusted_prevalence=4.,
            age_adjusted_ci_lower=3., age_adjusted_ci_upper=5., carry_forward=False)])
        ihme = pd.DataFrame([dict(year=2018, fips="55079", cause_id=494,
            cause_name="Stroke", yll_rate=12., lower=11., upper=13.,
            national_county_rank=1, burden_percentile=99.)])
        fn = data_access.get_places_ihme_county_trend_context.__wrapped__
        def execute(source):
            plan = resolved(CASES[4])
            with patch.object(data_access, "get_places_county_measure_trend", return_value=places), \
                 patch.object(data_access, "get_cause_trend", return_value=source), \
                 patch.dict("ai.executor.APPROVED_FUNCTIONS",
                            {"get_places_ihme_county_trend_context": fn}):
                bundle = execute_plan(plan)
            verify_receipt(bundle, plan, required=True)
            return bundle
        valid = execute(ihme)
        frame = valid.items[0].data
        self.assertEqual(frame.analysis_year.tolist(), [2018, 2019])
        self.assertEqual(frame.ihme_available.tolist(), [True, False])
        self.assertEqual(frame.loc[0, ["ihme_yll_rate", "ihme_yll_lower", "ihme_yll_upper"]].tolist(),
                         [12., 11., 13.])
        self.assertTrue(frame.loc[1, ["ihme_yll_rate", "ihme_yll_lower", "ihme_yll_upper"]].isna().all())
        for source in (ihme.assign(lower=-1.), ihme.assign(lower=None),
                       ihme.assign(upper=1.), ihme.assign(lower=float("inf")),
                       ihme.assign(lower="11")):
            before = source.copy(deep=True)
            with self.subTest(source=source):
                with self.assertRaises(ConstraintViolation) as cm:
                    execute(source)
                self.assertIn(INTERVAL_WARNING, str(cm.exception))
                pd.testing.assert_frame_equal(source, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
