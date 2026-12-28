"""V1.4 Packet 3: conservative coverage and comparability diagnostics.

The contracts do not query data, grant execution rights, certify a county universe,
or amend the historic source evidence. Production integration is a later packet.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum
import re
from types import MappingProxyType

from ai.provenance_registry import (
    PACKET1_EVIDENCE, ProvenanceError, RawEstimate, ReviewStatus,
    SourceObservation, diagnostic_preview, resolve_measurement,
)

PACKET2_SHA = "b4d075b418f9f303c8360a233142ea78dbded5eb"
CONTRACT_VERSION = "1.4-packet3.1"
_PREFIX = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"


class CoverageError(ValueError):
    """Stable diagnostic reason; no substitute population or scope."""


class PartitionState(str, Enum):
    ABSENT_FROM_PACKET1_INVENTORY = "absent_from_packet1_inventory"
    EMPTY_ORIGINAL_SAMPLE = "empty_original_sample"
    SHORT_ORIGINAL_SAMPLE = "short_original_sample"
    SAMPLED_RECORDS_ONLY = "sampled_records_only"
    UNREVIEWED = "unreviewed"


@dataclass(frozen=True)
class PartitionEvidence:
    source_file: str
    state: PartitionState
    source_rows: int | None
    evidence_ref: str = PACKET1_EVIDENCE

    @property
    def blocks_coverage(self) -> bool:
        return self.state in {
            PartitionState.ABSENT_FROM_PACKET1_INVENTORY,
            PartitionState.EMPTY_ORIGINAL_SAMPLE,
            PartitionState.SHORT_ORIGINAL_SAMPLE,
        }


def _filename(family: str, year: int, sex: str, version: str = "Y2026M03D18") -> str:
    return f"{_PREFIX}{family}_{year}_{sex}_{version}.CSV"


# Exact missing filename combinations reported by the operator's Packet 1 log.
# Missing in this inventory does not establish that IHME never published them.
_ABSENT = frozenset(
    _filename(family, year, sex)
    for family, sex in (
        ("BURDEN_CVD_STROKE_SUBHEM", "BOTH"),
        ("BURDEN_NEO_LEUKEMIA_II_ACUTE", "BOTH"),
        ("PAF_RESP", "MALE"),
    )
    for year in range(2000, 2020)
)
# The 120 logged zero-row entries are aggregate counts; only these six exact
# original empty filenames were independently inspected in Packet 1.
_EMPTY = frozenset(
    _filename(f"{dataset}_NEO_{cause}", 2000, "MALE")
    for dataset in ("BURDEN", "PAF")
    for cause in ("BREAST", "OVARIAN", "UTERINE")
)
_SHORT = MappingProxyType({
    _filename("BURDEN_ALL_CAUSES", 2000, "BOTH"): 44089,
    _filename("BURDEN_ALL_CAUSES", 2009, "BOTH"): 57199,
})
_SAMPLED = frozenset(
    _filename(f"{dataset}_{cause}", 2019, "BOTH")
    for dataset in ("BURDEN", "PAF")
    for cause in ("CVD_IHD", "DIABETES", "NEO_COLORECTAL")
) | frozenset(
    _filename(family, 2019, "BOTH", "Y2026M01D06")
    for family in ("MEAN_BMI", "OBESITY", "OVERWEIGHT")
)


def partition_evidence(source_file: str) -> PartitionEvidence:
    if type(source_file) is not str or not source_file:
        raise CoverageError("SOURCE_FILENAME_REQUIRED")
    if source_file in _ABSENT:
        return PartitionEvidence(source_file, PartitionState.ABSENT_FROM_PACKET1_INVENTORY, None)
    if source_file in _EMPTY:
        return PartitionEvidence(source_file, PartitionState.EMPTY_ORIGINAL_SAMPLE, 0)
    if source_file in _SHORT:
        return PartitionEvidence(source_file, PartitionState.SHORT_ORIGINAL_SAMPLE, _SHORT[source_file])
    if source_file in _SAMPLED:
        return PartitionEvidence(source_file, PartitionState.SAMPLED_RECORDS_ONLY, None)
    return PartitionEvidence(source_file, PartitionState.UNREVIEWED, None)


class ScopeKind(str, Enum):
    COUNTY_SET = "county_set"
    STATE = "state"
    NATIONAL = "national"


@dataclass(frozen=True, order=True)
class CountyKey:
    fips: str
    location_id: int


@dataclass(frozen=True)
class CountyScope:
    kind: ScopeKind
    geography_vintage: str
    universe_reference: str
    counties: tuple[CountyKey, ...]
    state_fips: str | None = None


@dataclass(frozen=True)
class CountyCell:
    county: CountyKey
    observation: SourceObservation
    estimate: RawEstimate | None


class CoverageStatus(str, Enum):
    BLOCKED_HISTORICAL_ANOMALY = "blocked_historical_anomaly"
    UNREVIEWED_MEASUREMENT = "unreviewed_measurement"
    INCOMPLETE = "incomplete"
    EXACT_DECLARED_SCOPE = "exact_declared_scope"


@dataclass(frozen=True)
class CoverageAssessment:
    status: CoverageStatus
    scope: CountyScope
    requested: SourceObservation
    partition: PartitionEvidence
    expected_count: int
    observed_count: int
    missing: tuple[CountyKey, ...]
    unexpected: tuple[CountyKey, ...]
    duplicates: tuple[CountyKey, ...]
    invalid: tuple[CountyKey, ...]
    reasons: tuple[str, ...]
    contract_version: str = CONTRACT_VERSION

    @property
    def authorizes_execution(self) -> bool:
        return False

    @property
    def certifies_geographic_universe(self) -> bool:
        # Set equality against caller-supplied scope is not external universe validation.
        return False

    @property
    def authenticates_records(self) -> bool:
        return False


def _nonblank(value: object) -> bool:
    return type(value) is str and bool(value.strip())


def _validate_county(county: CountyKey) -> None:
    if (type(county) is not CountyKey
            or type(county.fips) is not str
            or re.fullmatch(r"[0-9]{5}", county.fips) is None
            or county.fips[:2] == "00"
            or county.fips[2:] == "000"
            or type(county.location_id) is not int
            or county.location_id <= 0):
        raise CoverageError("INVALID_COUNTY_KEY")


def _scope_keys(scope: CountyScope) -> tuple[CountyKey, ...]:
    if (type(scope) is not CountyScope or type(scope.kind) is not ScopeKind
            or not _nonblank(scope.geography_vintage)
            or not _nonblank(scope.universe_reference)
            or type(scope.counties) is not tuple or not scope.counties):
        raise CoverageError("EXPLICIT_GEOGRAPHIC_UNIVERSE_REQUIRED")
    for county in scope.counties:
        _validate_county(county)
    if (len({c.fips for c in scope.counties}) != len(scope.counties)
            or len({c.location_id for c in scope.counties}) != len(scope.counties)):
        raise CoverageError("DUPLICATE_OR_AMBIGUOUS_SCOPE_KEY")
    if scope.kind is ScopeKind.STATE:
        if (type(scope.state_fips) is not str
                or re.fullmatch(r"[0-9]{2}", scope.state_fips) is None
                or scope.state_fips == "00"
                or any(c.fips[:2] != scope.state_fips for c in scope.counties)):
            raise CoverageError("STATE_SCOPE_MISMATCH")
    elif scope.state_fips is not None:
        raise CoverageError("UNEXPECTED_STATE_SCOPE")
    return tuple(sorted(scope.counties))


def assess_county_coverage(
    scope: CountyScope, requested: SourceObservation, cells: tuple[CountyCell, ...],
) -> CoverageAssessment:
    """Audit exact keys and raw values supplied by an upstream read-only query.

    The expected universe and cells are inputs, not independently authenticated.
    Historical anomaly flags cannot be bypassed by supplying a convenient subset.
    """
    keys = _scope_keys(scope)
    if type(requested) is not SourceObservation or type(cells) is not tuple:
        raise CoverageError("TYPED_COVERAGE_INPUT_REQUIRED")
    part = partition_evidence(requested.source_file)
    for cell in cells:
        if type(cell) is not CountyCell:
            raise CoverageError("TYPED_COUNTY_CELL_REQUIRED")
        _validate_county(cell.county)
    expected = set(keys)
    counts = Counter(cell.county for cell in cells)
    missing = tuple(sorted(expected - counts.keys()))
    unexpected = tuple(sorted(counts.keys() - expected))
    duplicates = tuple(sorted(key for key, count in counts.items() if count != 1))
    invalid = set()
    reasons = set()
    try:
        resolve_measurement(requested)
    except ProvenanceError:
        reasons.add("UNREVIEWED_MEASUREMENT")
    for cell in cells:
        if type(cell.observation) is not SourceObservation or cell.observation != requested:
            invalid.add(cell.county)
            reasons.add("OBSERVATION_IDENTITY_MISMATCH")
            continue
        if cell.estimate is None:
            invalid.add(cell.county)
            reasons.add("MISSING_ESTIMATE")
            continue
        try:
            diagnostic_preview(cell.observation, cell.estimate)
        except ProvenanceError:
            invalid.add(cell.county)
            reasons.add("INVALID_OR_UNREVIEWED_ESTIMATE")
    if missing:
        reasons.add("MISSING_COUNTY_KEYS")
    if unexpected:
        reasons.add("UNEXPECTED_COUNTY_KEYS")
    if duplicates:
        reasons.add("DUPLICATE_COUNTY_KEYS")
    if part.blocks_coverage:
        status = CoverageStatus.BLOCKED_HISTORICAL_ANOMALY
        reasons.add(part.state.value.upper())
    elif "UNREVIEWED_MEASUREMENT" in reasons:
        status = CoverageStatus.UNREVIEWED_MEASUREMENT
    elif reasons:
        status = CoverageStatus.INCOMPLETE
    else:
        status = CoverageStatus.EXACT_DECLARED_SCOPE
    return CoverageAssessment(
        status, scope, requested, part, len(keys), len(cells), missing, unexpected,
        duplicates, tuple(sorted(invalid)), tuple(sorted(reasons)),
    )


def assess_ranking_coverage(
    scope: CountyScope, requested: SourceObservation, cells: tuple[CountyCell, ...],
) -> CoverageAssessment:
    """Validate a declared ranking universe; do not rank or certify completeness of the universe."""
    if len(_scope_keys(scope)) < 2:
        raise CoverageError("RANKING_REQUIRES_MULTIPLE_COUNTIES")
    return assess_county_coverage(scope, requested, cells)


class ComparisonKind(str, Enum):
    TREND = "trend"
    SEX = "sex"
    RACE = "race"
    AGE = "age"
    COUNTY = "county"
    CROSS_SOURCE_CONTEXT = "cross_source_context"


class ComparisonStatus(str, Enum):
    BLOCKED = "blocked"
    DIAGNOSTIC_COMPATIBLE = "diagnostic_compatible"


@dataclass(frozen=True)
class ComparisonOperand:
    scope: CountyScope
    observation: SourceObservation
    cells: tuple[CountyCell, ...]


@dataclass(frozen=True)
class ComparisonAssessment:
    kind: ComparisonKind
    status: ComparisonStatus
    reasons: tuple[str, ...]
    left_coverage: CoverageAssessment | None
    right_coverage: CoverageAssessment | None
    contract_version: str = CONTRACT_VERSION

    @property
    def authorizes_execution(self) -> bool:
        return False

    @property
    def certifies_scientific_comparability(self) -> bool:
        return False


def assess_comparison(
    kind: ComparisonKind, left: ComparisonOperand, right: ComparisonOperand,
) -> ComparisonAssessment:
    """Require exact controlled differences and independently assess both scopes.

    Diagnostic compatibility is never public authorization. PLACES, cross-source
    comparisons, race mappings and age comparison mappings await reviewed contracts.
    """
    if type(kind) is not ComparisonKind or any(type(v) is not ComparisonOperand for v in (left, right)):
        raise CoverageError("TYPED_COMPARISON_REQUIRED")
    policy_blocks = {
        ComparisonKind.CROSS_SOURCE_CONTEXT: "UNREVIEWED_CROSS_SOURCE_CONTRACT",
        ComparisonKind.RACE: "UNREVIEWED_RACE_COMPARISON",
        ComparisonKind.AGE: "UNREVIEWED_AGE_COMPARISON",
    }
    if kind in policy_blocks:
        return ComparisonAssessment(kind, ComparisonStatus.BLOCKED,
                                    (policy_blocks[kind],), None, None)
    a = assess_county_coverage(left.scope, left.observation, left.cells)
    b = assess_county_coverage(right.scope, right.observation, right.cells)
    reasons = set()
    if a.status is not CoverageStatus.EXACT_DECLARED_SCOPE:
        reasons.add("LEFT_COVERAGE_NOT_EXACT")
    if b.status is not CoverageStatus.EXACT_DECLARED_SCOPE:
        reasons.add("RIGHT_COVERAGE_NOT_EXACT")
    try:
        l = resolve_measurement(left.observation)
        r = resolve_measurement(right.observation)
    except ProvenanceError:
        reasons.add("UNREVIEWED_MEASUREMENT")
        return ComparisonAssessment(kind, ComparisonStatus.BLOCKED,
                                    tuple(sorted(reasons)), a, b)

    if l.definition != r.definition or l.filename_version != r.filename_version:
        reasons.add("MEASUREMENT_OR_VERSION_MISMATCH")
    if (l.definition.review is ReviewStatus.PROVISIONAL
            or r.definition.review is ReviewStatus.PROVISIONAL):
        reasons.add("PROVISIONAL_MEASUREMENT")
    x, y = left.observation, right.observation
    if (x.cause_id, x.cause_name) != (y.cause_id, y.cause_name):
        reasons.add("CAUSE_MISMATCH")
    if (x.age_group_id, x.age_name) != (y.age_group_id, y.age_name):
        reasons.add("AGE_BASIS_MISMATCH")
    if x.race_name != "Total" or y.race_name != "Total":
        reasons.add("UNREVIEWED_RACE_BASIS")
    if kind is ComparisonKind.TREND:
        if x.year >= y.year:
            reasons.add("TREND_REQUIRES_INCREASING_DISTINCT_YEARS")
    elif x.year != y.year:
        reasons.add("YEAR_MISMATCH")
    if kind is ComparisonKind.SEX:
        if {x.sex_name, y.sex_name} != {"Female", "Male"}:
            reasons.add("SEX_COMPARISON_REQUIRES_DISJOINT_GROUPS")
    elif x.sex_name != y.sex_name:
        reasons.add("SEX_BASIS_MISMATCH")
    if (left.scope.geography_vintage, left.scope.universe_reference) != (
            right.scope.geography_vintage, right.scope.universe_reference):
        reasons.add("GEOGRAPHY_UNIVERSE_MISMATCH")
    lk, rk = _scope_keys(left.scope), _scope_keys(right.scope)
    if kind is ComparisonKind.COUNTY:
        if (left.scope.kind is not ScopeKind.COUNTY_SET
                or right.scope.kind is not ScopeKind.COUNTY_SET
                or len(lk) != 1 or len(rk) != 1
                or lk[0].fips == rk[0].fips or lk[0].location_id == rk[0].location_id):
            reasons.add("COUNTY_COMPARISON_REQUIRES_DISTINCT_SINGLETONS")
    elif (left.scope.kind, left.scope.state_fips, lk) != (
            right.scope.kind, right.scope.state_fips, rk):
        reasons.add("GEOGRAPHIC_SCOPE_MISMATCH")
    return ComparisonAssessment(
        kind, ComparisonStatus.BLOCKED if reasons else ComparisonStatus.DIAGNOSTIC_COMPATIBLE,
        tuple(sorted(reasons)), a, b,
    )
