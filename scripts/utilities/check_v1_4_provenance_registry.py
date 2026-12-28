"""Offline Packet 2 contract checks; replay operator evidence, not live qualification."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.provenance_registry import (
    Dataset, Unit, ReviewStatus, SourceObservation, RawEstimate,
    ProvenanceError, resolve_measurement, diagnostic_preview, assess_inventory,
    EXPECTED_INVENTORY_SHA256, EXPECTED_INVENTORY_COUNT, BASELINE_SHA,
    PACKET1_EVIDENCE,
)

EVIDENCE = json.loads((ROOT / PACKET1_EVIDENCE).read_text(encoding="utf-8"))
PREFIX = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"


def observation(sample):
    dataset = Dataset(sample["dataset"])
    version = EVIDENCE["inventory"]["filename_versions"][dataset.value]
    return SourceObservation(
        PREFIX + sample["family"] + "_2019_BOTH_" + version + ".CSV",
        dataset, 2019, "Both", "Total", 38, "20 plus, age standardized",
        sample["measure_id"], sample["measure_name"], sample["metric_id"],
        sample["metric_name"], sample["subtype"], sample["cause_id"], sample["cause_name"],
    )


BURDEN = observation(EVIDENCE["samples"][0])
PAF = observation(EVIDENCE["samples"][3])
BMI = observation(EVIDENCE["samples"][6])
OBESITY = observation(EVIDENCE["samples"][7])


class RegistryTests(unittest.TestCase):
    def test_evidence_identity(self):
        self.assertEqual(EVIDENCE["baseline"], BASELINE_SHA)
        self.assertEqual(EVIDENCE["inventory"]["files"], EXPECTED_INVENTORY_COUNT)
        self.assertEqual(EVIDENCE["inventory"]["filename_size_sha256"], EXPECTED_INVENTORY_SHA256)
        self.assertFalse(EVIDENCE["inventory"]["authenticates_file_contents"])

    def test_all_eighteen_reference_triples(self):
        count = 0
        for sample in EVIDENCE["samples"]:
            row = observation(sample)
            multiplier = 100 if row.dataset is Dataset.PAF or row.subtype in ("obesity", "overweight") else 1
            for values in sample["values"]:
                with self.subTest(family=sample["family"], values=values):
                    raw = RawEstimate(*values)
                    preview = diagnostic_preview(row, raw)
                    self.assertIs(preview.raw, raw)
                    for actual, expected in zip((preview.value, preview.lower, preview.upper), values):
                        self.assertAlmostEqual(actual, expected * multiplier, places=11)
                    self.assertFalse(preview.authorizes_execution)
                    count += 1
        self.assertEqual(count, 18)

    def test_published_nine_yll_values(self):
        count = 0
        for sample in EVIDENCE["samples"]:
            if "published_rounded_yll" in sample:
                self.assertEqual([round(v) for v in sample["values"][0]], sample["published_rounded_yll"])
                count += 3
        self.assertEqual(count, 9)

    def test_same_metric_different_units(self):
        burden = resolve_measurement(BURDEN).definition
        obesity = resolve_measurement(OBESITY).definition
        self.assertEqual(burden.metric_id, obesity.metric_id)
        self.assertEqual(burden.raw_unit, Unit.YLL_PER_100000)
        self.assertEqual(obesity.raw_unit, Unit.FRACTION)
        self.assertEqual(obesity.display_unit, Unit.PERCENT)

    def test_paf_review_provisional(self):
        d = resolve_measurement(PAF).definition
        self.assertEqual(d.review, ReviewStatus.PROVISIONAL)
        self.assertEqual(d.display_multiplier, 100)
        self.assertIn("total cause-specific YLLs", d.denominator)

    def test_bmi_review_provisional(self):
        d = resolve_measurement(BMI).definition
        self.assertEqual(d.review, ReviewStatus.PROVISIONAL)
        self.assertEqual(d.display_unit, Unit.BMI_KG_M2)

    def test_burden_not_total(self):
        r = resolve_measurement(BURDEN)
        self.assertEqual(r.definition.attribution, "non-optimal BMI")
        self.assertFalse(r.authorizes_execution)
        self.assertEqual(r.source.age_name, "20 plus, age standardized")

    def test_unknown_source_rejected(self):
        for filename in ("", "file.csv", "/" + BURDEN.source_file,
                         BURDEN.source_file + ".bak", BURDEN.source_file.lower()):
            with self.subTest(filename=filename), self.assertRaises(ProvenanceError):
                resolve_measurement(replace(BURDEN, source_file=filename))

    def test_unknown_version(self):
        with self.assertRaisesRegex(ProvenanceError, "UNREVIEWED_FILENAME_VERSION"):
            resolve_measurement(replace(BURDEN, source_file=BURDEN.source_file.replace("Y2026M03D18", "Y2027M01D01")))

    def test_unknown_dataset(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, dataset="PLACES"))

    def test_same_id_wrong_family(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(OBESITY, source_file=BMI.source_file))

    def test_wrong_dataset_partition(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, source_file=PAF.source_file))

    def test_future_year(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, year=2024))

    def test_sex_mismatch(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, sex_name="Female"))

    def test_age_unknown(self):
        for age_id, name in ((38, "All ages"), (5, "20 plus, age standardized"), (True, "20 plus, age standardized")):
            with self.subTest(age_id=age_id, name=name), self.assertRaises(ProvenanceError):
                resolve_measurement(replace(BURDEN, age_group_id=age_id, age_name=name))

    def test_missing_population(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, race_name=" "))

    def test_cause_mismatch(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, cause_id=587))

    def test_unknown_cause(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BURDEN, source_file=BURDEN.source_file.replace("CVD_IHD", "UNKNOWN")))

    def test_unreviewed_observed_cause(self):
        with self.assertRaisesRegex(ProvenanceError, "UNREVIEWED_CAUSE"):
            resolve_measurement(replace(BURDEN, source_file=BURDEN.source_file.replace("CVD_IHD", "ALL_CAUSES")))

    def test_bmi_cause_invalid(self):
        with self.assertRaises(ProvenanceError):
            resolve_measurement(replace(BMI, cause_id=493))

    def test_invalid_measure_metadata(self):
        for fields in ({"metric_name": "Percent"}, {"measure_id": 5}, {"metric_id": True},
                       {"measure_name": "YLL"}, {"subtype": "obesity"}):
            with self.subTest(fields=fields), self.assertRaises(ProvenanceError):
                resolve_measurement(replace(BURDEN, **fields))

    def test_fraction_outside_domain(self):
        for raw in (RawEstimate(0.3, 0.2, 1.1), RawEstimate(24.3, 12.3, 35.0)):
            with self.subTest(raw=raw), self.assertRaisesRegex(ProvenanceError, "FRACTION_OUT_OF_RANGE"):
                diagnostic_preview(PAF, raw)

    def test_nonfinite_and_invalid_bounds(self):
        for raw in (RawEstimate(float("nan"), 0, 1), RawEstimate(0.5, 0.6, 0.7),
                    RawEstimate(0.5, -0.1, 0.7), RawEstimate(0.5, 0.1, float("inf")),
                    RawEstimate(True, 0, 1), RawEstimate("0.5", 0, 1),
                    RawEstimate(10**400, 0, 10**400)):
            with self.subTest(raw=raw), self.assertRaises(ProvenanceError):
                diagnostic_preview(OBESITY, raw)

    def test_true_zero_preserved(self):
        self.assertEqual(diagnostic_preview(PAF, RawEstimate(0, 0, 0)).value, 0)

    def test_double_conversion_rejected(self):
        p = diagnostic_preview(PAF, RawEstimate(0.25, 0.1, 0.4))
        with self.assertRaisesRegex(ProvenanceError, "RAW_ESTIMATE_REQUIRED"):
            diagnostic_preview(PAF, p)

    def test_inventory_canonical_order(self):
        rows = [("B.CSV", 7), ("A.CSV", 3)]
        expected = sha256(b"A.CSV\t3\nB.CSV\t7\n").hexdigest()
        a = assess_inventory(rows)
        self.assertEqual(a.sha256, expected)
        self.assertEqual(a, assess_inventory(reversed(rows)))
        self.assertFalse(a.matches_packet1)
        self.assertFalse(a.authenticates_file_contents)

    def test_inventory_changes_detected(self):
        a = assess_inventory([("A.CSV", 100)])
        b = assess_inventory([("A.CSV", 101)])
        self.assertNotEqual(a.sha256, b.sha256)

    def test_inventory_duplicate_rejected(self):
        with self.assertRaisesRegex(ProvenanceError, "DUPLICATE"):
            assess_inventory([("A.CSV", 1), ("A.CSV", 1)])

    def test_inventory_invalid_records(self):
        for row in (("A.CSV", -1), ("A.CSV", True), ("../A.CSV", 1),
                    ("A\tB.CSV", 1), ("A\nB.CSV", 1), ("", 1)):
            with self.subTest(row=row), self.assertRaises(ProvenanceError):
                assess_inventory([row])

    def test_no_automatic_activation(self):
        for sample in EVIDENCE["samples"]:
            self.assertFalse(resolve_measurement(observation(sample)).authorizes_execution)
        self.assertFalse(assess_inventory([]).matches_packet1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
