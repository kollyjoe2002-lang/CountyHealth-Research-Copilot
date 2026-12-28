"""Offline signed-interval contract checks; not real-data qualification."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.provenance_registry import (
    Dataset, ProvenanceError, RawEstimate, ReviewStatus, SourceObservation,
    diagnostic_preview, resolve_measurement,
)
from ai.uncertainty_contract import assess_interval, IntervalState, METHODOLOGY_EVIDENCE
from check_v1_4_provenance_registry import BURDEN, PAF, BMI, OBESITY

EVIDENCE = json.loads((ROOT / METHODOLOGY_EVIDENCE).read_text(encoding="utf-8"))
CELL = EVIDENCE["operator_source_cell"]
DEMENTIA = replace(BURDEN, source_file=CELL["source_file"], cause_id=543,
                   cause_name="Alzheimer's disease and other dementias")
DEMENTIA_PAF = replace(PAF, source_file=DEMENTIA.source_file.replace("BURDEN_", "PAF_"),
                       cause_id=543, cause_name=DEMENTIA.cause_name)


class SignedUncertaintyTests(unittest.TestCase):
    def test_exact_milwaukee_cell_preserved(self):
        raw = RawEstimate(CELL["value"], CELL["lower"], CELL["upper"])
        result = assess_interval(DEMENTIA, raw)
        self.assertIs(result.raw, raw)
        self.assertEqual(result.state, IntervalState.SIGNED_REVIEWED)
        self.assertTrue(result.includes_zero)
        self.assertEqual(result.measurement.definition.review, ReviewStatus.PROVISIONAL)
        self.assertEqual(result.measurement.evidence_reference, METHODOLOGY_EVIDENCE)
        self.assertFalse(result.authorizes_execution)
        self.assertFalse(result.authorizes_presentation)
        self.assertFalse(result.measurement.authorizes_execution)

    def test_paf_signed_lower_preserved(self):
        raw = RawEstimate(.12, -.055, .36)
        result = assess_interval(DEMENTIA_PAF, raw)
        self.assertEqual(result.state, IntervalState.SIGNED_REVIEWED)
        self.assertEqual(result.raw, raw)
        self.assertTrue(result.includes_zero)

    def test_zero_edge_cases(self):
        for raw, includes in [(RawEstimate(0, 0, 0), True),
                              (RawEstimate(.2, 0, .3), True),
                              (RawEstimate(.2, .1, .3), False),
                              (RawEstimate(0, -.1, .3), True)]:
            with self.subTest(raw=raw):
                self.assertEqual(assess_interval(DEMENTIA_PAF, raw).includes_zero, includes)

    def test_nonnegative_legacy_measure(self):
        for row in (BURDEN, PAF, BMI, OBESITY):
            with self.subTest(row=row):
                result = assess_interval(row, RawEstimate(.2, .1, .3))
                self.assertEqual(result.state, IntervalState.NONNEGATIVE)
                self.assertFalse(result.authorizes_presentation)

    def test_missing_raw_preserved(self):
        raw = RawEstimate(None, None, None)
        result = assess_interval(DEMENTIA, raw)
        self.assertIs(result.raw, raw)
        self.assertEqual(result.state, IntervalState.MISSING)
        self.assertIsNone(result.includes_zero)
        self.assertFalse(result.authorizes_presentation)

    def test_partial_missing_rejected(self):
        for raw in (RawEstimate(None, 0, 1), RawEstimate(.2, None, 1),
                    RawEstimate(.2, .1, None)):
            with self.subTest(raw=raw), self.assertRaisesRegex(ProvenanceError, "INCOMPLETE_INTERVAL"):
                assess_interval(DEMENTIA, raw)

    def test_negative_point_estimate_blocked(self):
        for row in (DEMENTIA, DEMENTIA_PAF):
            with self.subTest(row=row), self.assertRaisesRegex(ProvenanceError, "NEGATIVE_POINT"):
                assess_interval(row, RawEstimate(-.1, -.3, .2))

    def test_no_global_signed_interval_permission(self):
        for row in (BURDEN, PAF, BMI, OBESITY):
            with self.subTest(row=row), self.assertRaisesRegex(ProvenanceError, "SIGNED_INTERVAL_UNREVIEWED"):
                assess_interval(row, RawEstimate(.2, -.1, .3))

    def test_invalid_fraction_upper(self):
        for row in (DEMENTIA_PAF, PAF, OBESITY):
            with self.subTest(row=row), self.assertRaisesRegex(ProvenanceError, "FRACTION_OUT_OF_RANGE"):
                assess_interval(row, RawEstimate(.2, 0, 1.01))

    def test_invalid_intervals(self):
        for raw in (RawEstimate(1, 2, 3), RawEstimate(1, 0, .5),
                    RawEstimate(float("nan"), 0, 1), RawEstimate(1, -float("inf"), 2),
                    RawEstimate(1, 0, float("inf")), RawEstimate(True, 0, 2),
                    RawEstimate("1", 0, 2), RawEstimate(10**400, 0, 10**400)):
            with self.subTest(raw=raw), self.assertRaisesRegex(ProvenanceError, "INVALID_ESTIMATE"):
                assess_interval(DEMENTIA, raw)

    def test_unreviewed_identity_cannot_use_signed_rule(self):
        for fields in (
            {"source_file": DEMENTIA.source_file.replace("Y2026M03D18", "Y2027M01D01")},
            {"source_file": DEMENTIA.source_file.replace("NEURO_DEMENTIA", "CVD_IHD")},
            {"source_file": DEMENTIA.source_file.replace("BURDEN_", "PAF_")},
            {"cause_id": 493},
            {"cause_name": "dementia"},
            {"age_group_id": 17, "age_name": "60 to 64"},
            {"measure_id": 5},
            {"metric_id": 2},
            {"year": 2018},
            {"sex_name": "Female"},
            {"race_name": ""},
        ):
            with self.subTest(fields=fields), self.assertRaises(ProvenanceError):
                assess_interval(replace(DEMENTIA, **fields), RawEstimate(1, -.5, 2))

    def test_previous_runtime_registry_still_withholds(self):
        with self.assertRaisesRegex(ProvenanceError, "UNREVIEWED_CAUSE"):
            resolve_measurement(DEMENTIA)
        with self.assertRaisesRegex(ProvenanceError, "INVALID_ESTIMATE"):
            diagnostic_preview(BURDEN, RawEstimate(1, -.5, 2))

    def test_assessment_cannot_be_reused_as_raw(self):
        result = assess_interval(DEMENTIA, RawEstimate(1, -.5, 2))
        with self.assertRaisesRegex(ProvenanceError, "RAW_ESTIMATE_REQUIRED"):
            assess_interval(DEMENTIA, result)

    def test_document_evidence_and_governance(self):
        import re
        self.assertEqual(EVIDENCE["study_doi"], "10.1186/s12916-026-04795-y")
        self.assertEqual(EVIDENCE["signed_interval_scope"]["cause_id"], 543)
        for d in EVIDENCE["documents"]:
            self.assertTrue(re.fullmatch("[0-9a-f]{64}", d["sha256"]))
        for key in ("document_authenticity_certified", "external_source_universe_certified",
                    "individual_cell_authenticity_certified", "release_authorized",
                    "presentation_authorized", "multidimensional_activation"):
            self.assertFalse(EVIDENCE[key])


if __name__ == "__main__":
    unittest.main(verbosity=2)
