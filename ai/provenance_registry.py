"""V1.4 Packet 2: read-only scientific metadata; never an execution authorization.

This module is deliberately not wired into production. Filename recognition and
inventory concordance do not authenticate individual source records or coverage.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from hashlib import sha256
from math import isfinite
import re
from types import MappingProxyType
from typing import Iterable

REGISTRY_VERSION = "1.4-packet2.1"
BASELINE_SHA = "3d0476fb4bb3ef25e944fe685da868127c349a92"
EXPECTED_INVENTORY_COUNT = 4800
EXPECTED_INVENTORY_SHA256 = "627feefdccc82ad87778fdb5cf58d72397bc96b2f76fc5e99437f533fa752bf6"
STUDY_DOI = "10.1186/s12916-026-04795-y"
SOURCE_CATALOG = "https://ghdx.healthdata.org/us-non-optimal-bmi-prevalence-ylls-2000-2019"
PACKET1_EVIDENCE = "docs/evidence/v1.4-packet1-source-concordance.json"


class ProvenanceError(ValueError):
    """Stable reason code without a guessed scientific interpretation."""


class Dataset(str, Enum):
    BURDEN = "BURDEN"
    PAF = "PAF"
    BMI = "BMI"


class ReviewStatus(str, Enum):
    PUBLISHED_SAMPLE_CORROBORATED = "published_sample_corroborated"
    PROVISIONAL = "provisional"


class Unit(str, Enum):
    YLL_PER_100000 = "YLLs per 100,000 population"
    FRACTION = "proportion"
    PERCENT = "percent"
    BMI_KG_M2 = "kg/m²"


@dataclass(frozen=True)
class MeasurementDefinition:
    dataset: Dataset
    measure_id: int
    measure_name: str
    metric_id: int
    metric_name: str
    subtype: str | None
    label: str
    raw_unit: Unit
    display_unit: Unit
    display_multiplier: int
    review: ReviewStatus
    attribution: str | None
    denominator: str
    limitations: str


_YLL = "YLLs (Years of Life Lost)"
_ATTRIBUTION = "non-optimal BMI"
_DEFINITIONS = MappingProxyType({
    Dataset.BURDEN: MeasurementDefinition(
        Dataset.BURDEN, 4, _YLL, 3, "Rate", None,
        "Years of life lost attributable to non-optimal BMI",
        Unit.YLL_PER_100000, Unit.YLL_PER_100000, 1,
        ReviewStatus.PUBLISHED_SAMPLE_CORROBORATED, _ATTRIBUTION,
        "100,000 population on the source age/population basis",
        "Published concordance is limited to three national 2019 estimates and bounds.",
    ),
    Dataset.PAF: MeasurementDefinition(
        Dataset.PAF, 4, _YLL, 2, "Percent", None,
        "Population attributable fraction of YLLs due to non-optimal BMI",
        Unit.FRACTION, Unit.PERCENT, 100, ReviewStatus.PROVISIONAL, _ATTRIBUTION,
        "total cause-specific YLLs on the source population basis",
        "Fraction interpretation corroborated by point estimates; not all published bounds or source definitions reconciled.",
    ),
})
_BMI = MappingProxyType({
    "MEAN_BMI": MeasurementDefinition(
        Dataset.BMI, 19, "Continuous", 1, "Number", "mean BMI", "Mean BMI",
        Unit.BMI_KG_M2, Unit.BMI_KG_M2, 1, ReviewStatus.PROVISIONAL, None,
        "not a rate denominator",
        "Original CSV sample matches warehouse; release documentation not independently verified.",
    ),
    "OBESITY": MeasurementDefinition(
        Dataset.BMI, 5, "Prevalence", 3, "Rate", "obesity", "Obesity prevalence",
        Unit.FRACTION, Unit.PERCENT, 100, ReviewStatus.PROVISIONAL, None,
        "source-defined population",
        "Proposed fraction scale; release-specific definitions and published concordance pending.",
    ),
    "OVERWEIGHT": MeasurementDefinition(
        Dataset.BMI, 5, "Prevalence", 3, "Rate", "overweight", "Overweight prevalence",
        Unit.FRACTION, Unit.PERCENT, 100, ReviewStatus.PROVISIONAL, None,
        "source-defined population",
        "Proposed fraction scale; threshold and inclusion of obesity must be verified before public use.",
    ),
})
# Only these exact cause identities have independent Packet 1 source samples.
# Broader coverage and cause mappings belong to Packet 3, not fuzzy matching.
_CAUSES = MappingProxyType({
    "CVD_IHD": (493, "Ischemic heart disease"),
    "DIABETES": (587, "Diabetes mellitus"),
    "NEO_COLORECTAL": (441, "Colon and rectum cancer"),
})
_FILENAME = re.compile(
    r"IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"
    r"(?P<family>[A-Z0-9_]+)_(?P<year>20(?:0[0-9]|1[0-9]))_"
    r"(?P<sex>BOTH|FEMALE|MALE)_(?P<version>Y[0-9]{4}M[0-9]{2}D[0-9]{2})\.CSV",
    re.ASCII,
)
_VERSIONS = MappingProxyType({
    Dataset.BURDEN: "Y2026M03D18",
    Dataset.PAF: "Y2026M03D18",
    Dataset.BMI: "Y2026M01D06",
})
_SEX = MappingProxyType({"BOTH": "Both", "FEMALE": "Female", "MALE": "Male"})


@dataclass(frozen=True)
class SourceObservation:
    source_file: str
    dataset: Dataset
    year: int
    sex_name: str
    race_name: str
    age_group_id: int
    age_name: str
    measure_id: int
    measure_name: str
    metric_id: int
    metric_name: str
    subtype: str | None = None
    cause_id: int | None = None
    cause_name: str | None = None


@dataclass(frozen=True)
class ResolvedMeasurement:
    definition: MeasurementDefinition
    source: SourceObservation
    filename_version: str
    registry_version: str = REGISTRY_VERSION
    evidence_reference: str = PACKET1_EVIDENCE

    @property
    def authorizes_execution(self) -> bool:
        # No activation transition is implemented in Packet 2.
        return False


def resolve_measurement(row: SourceObservation) -> ResolvedMeasurement:
    """Existing registry boundary; methodology review does not change runtime."""
    return _resolve_measurement(row, _CAUSES)


def resolve_methodology_measurement(row: SourceObservation) -> ResolvedMeasurement:
    """Additional reviewed dementia identity for offline methodology checks only."""
    causes = MappingProxyType({**_CAUSES,
        "NEURO_DEMENTIA": (543, "Alzheimer's disease and other dementias")})
    measurement = _resolve_measurement(row, causes)
    if row.cause_id == 543:
        # The source methodology does not certify this cell or promote it to
        # the three original published sample-corroborated cause identities.
        return replace(measurement,
            definition=replace(measurement.definition, review=ReviewStatus.PROVISIONAL,
                limitations="Dementia methodology reviewed; individual source cell authentication pending."),
            registry_version="1.4-signed-uncertainty.1",
            evidence_reference="docs/evidence/v1.4-ihme-methodology.json")
    return measurement


def _resolve_measurement(row: SourceObservation, causes) -> ResolvedMeasurement:
    """Recognize a reviewed source schema, not source authenticity or data availability.

    Initial population basis is deliberately limited to age group 38, the
    independently sampled age-standardized basis. No unknown fields are inferred.
    """
    if type(row) is not SourceObservation or type(row.dataset) is not Dataset:
        raise ProvenanceError("INVALID_SOURCE_OBSERVATION")
    if type(row.source_file) is not str:
        raise ProvenanceError("UNRECOGNIZED_SOURCE_FILENAME")
    match = _FILENAME.fullmatch(row.source_file)
    if match is None:
        raise ProvenanceError("UNRECOGNIZED_SOURCE_FILENAME")
    family, year, sex, version = (
        match.group(k) for k in ("family", "year", "sex", "version")
    )
    if version != _VERSIONS[row.dataset]:
        raise ProvenanceError("UNREVIEWED_FILENAME_VERSION")
    if type(row.year) is not int or row.year != int(year) or row.sex_name != _SEX[sex]:
        raise ProvenanceError("SOURCE_PARTITION_MISMATCH")
    if type(row.race_name) is not str or not row.race_name.strip():
        raise ProvenanceError("POPULATION_REQUIRED")
    if (type(row.age_group_id) is not int or row.age_group_id != 38
            or row.age_name != "20 plus, age standardized"):
        raise ProvenanceError("UNREVIEWED_AGE_BASIS")
    if row.dataset is Dataset.BMI:
        definition = _BMI.get(family)
        if definition is None:
            raise ProvenanceError("UNREVIEWED_SOURCE_FAMILY")
        if row.cause_id is not None or row.cause_name is not None:
            raise ProvenanceError("UNEXPECTED_CAUSE")
    else:
        prefix = row.dataset.value + "_"
        if not family.startswith(prefix):
            raise ProvenanceError("DATASET_FAMILY_MISMATCH")
        cause = causes.get(family[len(prefix):])
        if cause is None:
            raise ProvenanceError("UNREVIEWED_CAUSE")
        if type(row.cause_id) is not int or (row.cause_id, row.cause_name) != cause:
            raise ProvenanceError("SOURCE_CAUSE_MISMATCH")
        definition = _DEFINITIONS[row.dataset]
    if (type(row.measure_id) is not int or type(row.metric_id) is not int
            or (row.measure_id, row.measure_name, row.metric_id, row.metric_name, row.subtype)
            != (definition.measure_id, definition.measure_name, definition.metric_id,
                definition.metric_name, definition.subtype)):
        raise ProvenanceError("MEASUREMENT_CONTRACT_MISMATCH")
    return ResolvedMeasurement(definition, row, version)


@dataclass(frozen=True)
class RawEstimate:
    value: float
    lower: float
    upper: float


@dataclass(frozen=True)
class DiagnosticPreview:
    raw: RawEstimate
    value: float
    lower: float
    upper: float
    unit: Unit
    review: ReviewStatus
    measurement: ResolvedMeasurement

    @property
    def authorizes_execution(self) -> bool:
        return False


def diagnostic_preview(row: SourceObservation, raw: RawEstimate) -> DiagnosticPreview:
    """Preview proposed scale conversion; never emit an authorized report value."""
    measurement = resolve_measurement(row)
    if type(raw) is not RawEstimate:
        raise ProvenanceError("RAW_ESTIMATE_REQUIRED")
    vals = (raw.value, raw.lower, raw.upper)
    if any(type(v) not in (float, int) for v in vals):
        raise ProvenanceError("INVALID_ESTIMATE")
    try:
        valid = all(isfinite(v) for v in vals)
    except OverflowError:
        valid = False
    if not valid or not 0 <= raw.lower <= raw.value <= raw.upper:
        raise ProvenanceError("INVALID_ESTIMATE")
    definition = measurement.definition
    if definition.raw_unit is Unit.FRACTION and raw.upper > 1:
        raise ProvenanceError("FRACTION_OUT_OF_RANGE")
    converted = tuple(float(v) * definition.display_multiplier for v in vals)
    if not all(isfinite(v) for v in converted):
        raise ProvenanceError("INVALID_ESTIMATE")
    return DiagnosticPreview(raw, *converted, definition.display_unit, definition.review, measurement)


@dataclass(frozen=True)
class InventoryAssessment:
    file_count: int
    sha256: str
    matches_packet1: bool

    @property
    def authenticates_file_contents(self) -> bool:
        return False


def assess_inventory(rows: Iterable[tuple[str, int]]) -> InventoryAssessment:
    """Canonical filename/byte-size manifest, identical to Packet 1 procedure."""
    records: dict[str, int] = {}
    for name, size in rows:
        if (type(name) is not str or not name or not name.isascii()
                or any(c in name for c in "\\/:\t\r\n")
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
                or not name.endswith(".CSV")
                or type(size) is not int or size < 0):
            raise ProvenanceError("INVALID_INVENTORY_ENTRY")
        if name in records:
            raise ProvenanceError("DUPLICATE_INVENTORY_FILENAME")
        records[name] = size
    digest = sha256("".join(
        f"{name}\t{size}\n" for name, size in sorted(records.items())
    ).encode("utf-8")).hexdigest()
    count = len(records)
    return InventoryAssessment(count, digest,
                               count == EXPECTED_INVENTORY_COUNT and digest == EXPECTED_INVENTORY_SHA256)
