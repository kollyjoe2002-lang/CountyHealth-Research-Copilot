"""Packet 3 diagnostics, using Packet 1 reported evidence and synthetic county sets."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.provenance_registry import Dataset, PACKET1_EVIDENCE, RawEstimate, SourceObservation
from ai.coverage_contract import (
    ComparisonKind, ComparisonOperand, ComparisonStatus,
    CountyCell, CountyKey, CountyScope, CoverageError, CoverageStatus,
    PartitionState, ScopeKind, assess_comparison, assess_county_coverage,
    assess_ranking_coverage, partition_evidence,
)

PREFIX = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"
EVIDENCE = json.loads((ROOT / PACKET1_EVIDENCE).read_text(encoding="utf-8"))
MILWAUKEE = CountyKey("55079", 3686)
# Synthetic IDs/values: these are not actual county estimates or verified lookup mappings.
OTHER = CountyKey("55001", 999001)
THIRD = CountyKey("55003", 999002)
SCOPE = CountyScope(ScopeKind.STATE, "synthetic-test-vintage", "synthetic-test-universe",
                    (MILWAUKEE, OTHER), "55")


def filename(family, year=2019, sex="BOTH", version="Y2026M03D18"):
    return f"{PREFIX}{family}_{year}_{sex}_{version}.CSV"


ROW = SourceObservation(
    filename("BURDEN_CVD_IHD"), Dataset.BURDEN, 2019, "Both", "Total", 38,
    "20 plus, age standardized", 4, "YLLs (Years of Life Lost)", 3, "Rate",
    None, 493, "Ischemic heart disease",
)
ESTIMATE = RawEstimate(10, 5, 15)


def cells(row=ROW, scope=SCOPE, estimate=ESTIMATE):
    return tuple(CountyCell(c, row, estimate) for c in scope.counties)


def operand(row=ROW, scope=SCOPE, observed=None):
    return ComparisonOperand(scope, row, cells(row, scope) if observed is None else observed)


def with_year(row, year):
    stem, tail = row.source_file.rsplit(f"_{row.year}_", 1)
    return replace(row, year=year, source_file=f"{stem}_{year}_{tail}")


def with_sex(row, sex):
    return replace(row, sex_name=sex, source_file=row.source_file.replace("_BOTH_", f"_{sex.upper()}_"))


class HistoricalEvidenceTests(unittest.TestCase):
    def test_all_sixty_missing_partitions(self):
        count = 0
        for family, expected in EVIDENCE["coverage_findings"]["missing_combinations"].items():
            name, sex = family.rsplit("_", 1)
            for year in range(2000, 2020):
                observed = partition_evidence(filename(name, year, sex))
                self.assertIs(observed.state, PartitionState.ABSENT_FROM_PACKET1_INVENTORY)
                self.assertIsNone(observed.source_rows)
                self.assertTrue(observed.blocks_coverage)
                count += 1
            self.assertEqual(expected, 20)
        self.assertEqual(count, 60)

    def test_six_exact_empty_file_samples_only(self):
        for dataset in ("BURDEN", "PAF"):
            for cause in ("BREAST", "OVARIAN", "UTERINE"):
                name = f"{dataset}_NEO_{cause}"
                observed = partition_evidence(filename(name, 2000, "MALE"))
                self.assertIs(observed.state, PartitionState.EMPTY_ORIGINAL_SAMPLE)
                self.assertEqual(observed.source_rows, 0)
                self.assertTrue(observed.blocks_coverage)
                for year, sex in ((2001, "MALE"), (2000, "FEMALE"), (2000, "BOTH")):
                    self.assertIs(partition_evidence(filename(name, year, sex)).state,
                                  PartitionState.UNREVIEWED)

    def test_two_short_file_samples_and_normal_control(self):
        for item in EVIDENCE["coverage_findings"]["original_row_count_samples"]:
            evidence = partition_evidence(filename(item["family"], item["year"]))
            if item["year"] == 2019:
                self.assertIs(evidence.state, PartitionState.UNREVIEWED)
            else:
                self.assertIs(evidence.state, PartitionState.SHORT_ORIGINAL_SAMPLE)
                self.assertEqual(evidence.source_rows, item["rows"])
                self.assertTrue(evidence.blocks_coverage)

    def test_nine_sampled_partitions_are_not_complete(self):
        for item in EVIDENCE["samples"]:
            version = EVIDENCE["inventory"]["filename_versions"][item["dataset"]]
            e = partition_evidence(filename(item["family"], version=version))
            self.assertIs(e.state, PartitionState.SAMPLED_RECORDS_ONLY)
            self.assertIsNone(e.source_rows)
            self.assertFalse(e.blocks_coverage)

    def test_unknown_is_not_absent(self):
        self.assertIs(partition_evidence(filename("BURDEN_CVD_IHD", 2018)).state, PartitionState.UNREVIEWED)
        self.assertIs(partition_evidence("unrecognized.csv").state, PartitionState.UNREVIEWED)

    def test_missing_partition_never_overridden(self):
        row = replace(ROW, source_file=filename("BURDEN_CVD_STROKE_SUBHEM"))
        result = assess_county_coverage(SCOPE, row, cells(row))
        self.assertIs(result.status, CoverageStatus.BLOCKED_HISTORICAL_ANOMALY)
        self.assertIn("ABSENT_FROM_PACKET1_INVENTORY", result.reasons)

    def test_empty_partition_never_overridden_by_zero(self):
        row = replace(ROW, year=2000, sex_name="Male",
                      source_file=filename("BURDEN_NEO_BREAST", 2000, "MALE"))
        result = assess_county_coverage(SCOPE, row, cells(row, estimate=RawEstimate(0, 0, 0)))
        self.assertIs(result.status, CoverageStatus.BLOCKED_HISTORICAL_ANOMALY)
        self.assertIn("EMPTY_ORIGINAL_SAMPLE", result.reasons)

    def test_short_partition_never_overridden_by_small_subset(self):
        row = replace(ROW, year=2009, source_file=filename("BURDEN_ALL_CAUSES", 2009))
        result = assess_county_coverage(SCOPE, row, cells(row))
        self.assertIs(result.status, CoverageStatus.BLOCKED_HISTORICAL_ANOMALY)


class CountyCoverageTests(unittest.TestCase):
    def test_exact_declared_scope_not_national_certificate(self):
        scope = replace(SCOPE, kind=ScopeKind.NATIONAL, state_fips=None)
        result = assess_ranking_coverage(scope, ROW, cells(scope=scope))
        self.assertIs(result.status, CoverageStatus.EXACT_DECLARED_SCOPE)
        self.assertEqual(result.expected_count, 2)
        self.assertEqual(result.scope, scope)
        self.assertEqual(result.requested, ROW)
        self.assertFalse(result.certifies_geographic_universe)
        self.assertFalse(result.authenticates_records)
        self.assertFalse(result.authorizes_execution)

    def test_equal_row_count_wrong_counties_fails(self):
        observed = (CountyCell(MILWAUKEE, ROW, ESTIMATE), CountyCell(THIRD, ROW, ESTIMATE))
        result = assess_ranking_coverage(SCOPE, ROW, observed)
        self.assertIs(result.status, CoverageStatus.INCOMPLETE)
        self.assertEqual(result.missing, (OTHER,))
        self.assertEqual(result.unexpected, (THIRD,))

    def test_missing_county(self):
        result = assess_county_coverage(SCOPE, ROW, cells()[:1])
        self.assertIs(result.status, CoverageStatus.INCOMPLETE)
        self.assertEqual(len(result.missing), 1)

    def test_empty_result_not_zero(self):
        result = assess_county_coverage(SCOPE, ROW, ())
        self.assertIs(result.status, CoverageStatus.INCOMPLETE)
        self.assertEqual(len(result.missing), 2)

    def test_duplicate_rows(self):
        result = assess_county_coverage(SCOPE, ROW, cells() + cells()[:1])
        self.assertIn("DUPLICATE_COUNTY_KEYS", result.reasons)
        self.assertEqual(result.duplicates, (MILWAUKEE,))

    def test_null_estimate_rejected(self):
        result = assess_county_coverage(SCOPE, ROW, cells(estimate=None))
        self.assertIn("MISSING_ESTIMATE", result.reasons)
        self.assertEqual(len(result.invalid), 2)

    def test_real_numeric_zero_retained(self):
        self.assertIs(assess_county_coverage(SCOPE, ROW, cells(estimate=RawEstimate(0, 0, 0))).status,
                      CoverageStatus.EXACT_DECLARED_SCOPE)

    def test_wrong_population_even_equal_counts(self):
        for row in (with_sex(ROW, "Female"), replace(ROW, race_name="Black"), with_year(ROW, 2018)):
            with self.subTest(row=row):
                result = assess_county_coverage(SCOPE, ROW, cells(row))
                self.assertIn("OBSERVATION_IDENTITY_MISMATCH", result.reasons)

    def test_bad_values_fail(self):
        for raw in (RawEstimate(5, 6, 7), RawEstimate(float("nan"), 0, 1), RawEstimate(-1, -2, 0)):
            with self.subTest(raw=raw):
                result = assess_county_coverage(SCOPE, ROW, cells(estimate=raw))
                self.assertIn("INVALID_OR_UNREVIEWED_ESTIMATE", result.reasons)

    def test_unreviewed_measurement(self):
        row = replace(ROW, metric_id=2)
        self.assertIs(assess_county_coverage(SCOPE, row, cells(row)).status,
                      CoverageStatus.UNREVIEWED_MEASUREMENT)

    def test_county_fips_and_id_both_required(self):
        impostor = CountyKey(MILWAUKEE.fips, THIRD.location_id)
        result = assess_county_coverage(SCOPE, ROW, (CountyCell(impostor, ROW, ESTIMATE), cells()[1]))
        self.assertEqual(result.missing, (MILWAUKEE,))
        self.assertEqual(result.unexpected, (impostor,))

    def test_missing_explicit_universe(self):
        for scope in (replace(SCOPE, counties=()), replace(SCOPE, universe_reference=""),
                      replace(SCOPE, geography_vintage="")):
            with self.subTest(scope=scope), self.assertRaises(CoverageError):
                assess_county_coverage(scope, ROW, ())

    def test_duplicate_scope_keys(self):
        for counties in ((MILWAUKEE, MILWAUKEE),
                         (MILWAUKEE, CountyKey(MILWAUKEE.fips, OTHER.location_id)),
                         (MILWAUKEE, CountyKey(OTHER.fips, MILWAUKEE.location_id))):
            with self.subTest(counties=counties), self.assertRaises(CoverageError):
                assess_county_coverage(replace(SCOPE, counties=counties), ROW, ())

    def test_invalid_county_keys(self):
        for county in (CountyKey("55000", 1), CountyKey("5507", 1), CountyKey("00001", 1),
                       CountyKey("55079", True), CountyKey("55079", 0)):
            with self.subTest(county=county), self.assertRaises(CoverageError):
                assess_county_coverage(replace(SCOPE, counties=(county,)), ROW, ())

    def test_wrong_state(self):
        with self.assertRaisesRegex(CoverageError, "STATE_SCOPE_MISMATCH"):
            assess_county_coverage(replace(SCOPE, state_fips="56"), ROW, ())

    def test_unexpected_state_filter(self):
        with self.assertRaisesRegex(CoverageError, "UNEXPECTED_STATE_SCOPE"):
            assess_county_coverage(replace(SCOPE, kind=ScopeKind.NATIONAL), ROW, ())

    def test_ranking_requires_multiple_keys(self):
        with self.assertRaisesRegex(CoverageError, "RANKING_REQUIRES_MULTIPLE"):
            assess_ranking_coverage(replace(SCOPE, counties=(MILWAUKEE,)), ROW, ())

    def test_ranking_order_independent(self):
        result = assess_ranking_coverage(SCOPE, ROW, tuple(reversed(cells())))
        self.assertIs(result.status, CoverageStatus.EXACT_DECLARED_SCOPE)

    def test_unreviewed_partition_not_certified_even_if_exact(self):
        row = with_year(ROW, 2018)
        r = assess_county_coverage(SCOPE, row, cells(row))
        self.assertIs(r.partition.state, PartitionState.UNREVIEWED)
        self.assertFalse(r.authorizes_execution)


class ComparisonTests(unittest.TestCase):
    def assertBlocked(self, kind, left, right, reason):
        result = assess_comparison(kind, left, right)
        self.assertIs(result.status, ComparisonStatus.BLOCKED)
        self.assertIn(reason, result.reasons)
        self.assertFalse(result.authorizes_execution)

    def test_structural_trend_non_authorizing(self):
        a, b = operand(with_year(ROW, 2018)), operand()
        r = assess_comparison(ComparisonKind.TREND, a, b)
        self.assertIs(r.status, ComparisonStatus.DIAGNOSTIC_COMPATIBLE)
        self.assertFalse(r.authorizes_execution)
        self.assertFalse(r.left_coverage.certifies_geographic_universe)
        self.assertFalse(r.certifies_scientific_comparability)

    def test_trend_same_or_reversed_year(self):
        for left, right in ((operand(), operand()), (operand(), operand(with_year(ROW, 2018)))):
            self.assertBlocked(ComparisonKind.TREND, left, right, "TREND_REQUIRES_INCREASING_DISTINCT_YEARS")

    def test_trend_rejects_different_county_universe(self):
        a = operand(with_year(ROW, 2018))
        b = operand(scope=replace(SCOPE, counties=(MILWAUKEE, THIRD)))
        self.assertBlocked(ComparisonKind.TREND, a, b, "GEOGRAPHIC_SCOPE_MISMATCH")

    def test_trend_rejects_geography_vintage(self):
        a = operand(with_year(ROW, 2018))
        b = operand(scope=replace(SCOPE, geography_vintage="other-vintage"))
        self.assertBlocked(ComparisonKind.TREND, a, b, "GEOGRAPHY_UNIVERSE_MISMATCH")

    def test_trend_rejects_population_substitution(self):
        a = operand(with_year(ROW, 2018))
        b = operand(with_sex(ROW, "Female"))
        self.assertBlocked(ComparisonKind.TREND, a, b, "SEX_BASIS_MISMATCH")

    def test_sex_structural_disjoint_pair(self):
        a, b = operand(with_sex(ROW, "Female")), operand(with_sex(ROW, "Male"))
        r = assess_comparison(ComparisonKind.SEX, a, b)
        self.assertIs(r.status, ComparisonStatus.DIAGNOSTIC_COMPATIBLE)
        self.assertFalse(r.authorizes_execution)

    def test_sex_both_not_disjoint(self):
        self.assertBlocked(ComparisonKind.SEX, operand(), operand(with_sex(ROW, "Female")),
                           "SEX_COMPARISON_REQUIRES_DISJOINT_GROUPS")

    def test_sex_year_mismatch(self):
        a = operand(with_year(with_sex(ROW, "Female"), 2018))
        b = operand(with_sex(ROW, "Male"))
        self.assertBlocked(ComparisonKind.SEX, a, b, "YEAR_MISMATCH")

    def test_provisional_source_cannot_compare(self):
        p = replace(ROW, dataset=Dataset.PAF, metric_id=2, metric_name="Percent",
                    source_file=filename("PAF_CVD_IHD"))
        a, b = with_year(p, 2018), p
        self.assertBlocked(ComparisonKind.TREND,
                           operand(a, observed=cells(a, estimate=RawEstimate(.2, .1, .3))),
                           operand(b, observed=cells(b, estimate=RawEstimate(.2, .1, .3))),
                           "PROVISIONAL_MEASUREMENT")

    def test_same_metric_id_different_dataset(self):
        bmi = replace(ROW, dataset=Dataset.BMI, cause_id=None, cause_name=None,
                      measure_id=5, measure_name="Prevalence", subtype="obesity",
                      source_file=filename("OBESITY", version="Y2026M01D06"))
        self.assertBlocked(ComparisonKind.TREND, operand(with_year(ROW, 2018)),
                           operand(bmi, observed=cells(bmi, estimate=RawEstimate(.4, .3, .5))),
                           "MEASUREMENT_OR_VERSION_MISMATCH")

    def test_cause_mismatch(self):
        other = replace(ROW, cause_id=587, cause_name="Diabetes mellitus",
                        source_file=filename("BURDEN_DIABETES"))
        self.assertBlocked(ComparisonKind.TREND, operand(with_year(ROW, 2018)), operand(other),
                           "CAUSE_MISMATCH")

    def test_unknown_race_cannot_silently_compare(self):
        a = replace(with_year(ROW, 2018), race_name="Black")
        b = replace(ROW, race_name="Black")
        self.assertBlocked(ComparisonKind.TREND, operand(a), operand(b), "UNREVIEWED_RACE_BASIS")

    def test_age_race_and_cross_source_fail_closed(self):
        for kind, reason in ((ComparisonKind.AGE, "UNREVIEWED_AGE_COMPARISON"),
                             (ComparisonKind.RACE, "UNREVIEWED_RACE_COMPARISON"),
                             (ComparisonKind.CROSS_SOURCE_CONTEXT, "UNREVIEWED_CROSS_SOURCE_CONTRACT")):
            self.assertBlocked(kind, operand(), operand(), reason)

    def test_missing_coverage_blocks_comparison(self):
        a = with_year(ROW, 2018)
        self.assertBlocked(ComparisonKind.TREND, operand(a, observed=cells(a)[:1]), operand(),
                           "LEFT_COVERAGE_NOT_EXACT")

    def test_county_comparison_distinct_singletons(self):
        a = replace(SCOPE, kind=ScopeKind.COUNTY_SET, state_fips=None, counties=(MILWAUKEE,))
        b = replace(a, counties=(OTHER,))
        result = assess_comparison(ComparisonKind.COUNTY, operand(scope=a), operand(scope=b))
        self.assertIs(result.status, ComparisonStatus.DIAGNOSTIC_COMPATIBLE)
        self.assertFalse(result.authorizes_execution)

    def test_county_comparison_same_county_and_multiple_counties_blocked(self):
        a = replace(SCOPE, kind=ScopeKind.COUNTY_SET, state_fips=None, counties=(MILWAUKEE,))
        self.assertBlocked(ComparisonKind.COUNTY, operand(scope=a), operand(scope=a),
                           "COUNTY_COMPARISON_REQUIRES_DISTINCT_SINGLETONS")
        self.assertBlocked(ComparisonKind.COUNTY, operand(), operand(),
                           "COUNTY_COMPARISON_REQUIRES_DISTINCT_SINGLETONS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
