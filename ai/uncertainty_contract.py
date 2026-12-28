"""Source-specific, non-authorizing scientific uncertainty assessment.

The existing execution/presentation guards remain unchanged. The uploaded
IHME supplement documents signed intervals for dementia (Figure S39, p.87).
Do not generalize that observation to unknown causes, releases or measures.
"""
from dataclasses import dataclass
from enum import Enum
from math import isfinite

from ai.provenance_registry import (
    Dataset, ProvenanceError, RawEstimate, ResolvedMeasurement, SourceObservation,
    Unit, resolve_methodology_measurement,
)

METHODOLOGY_VERSION = "1.4-signed-uncertainty.1"
METHODOLOGY_EVIDENCE = "docs/evidence/v1.4-ihme-methodology.json"
SIGNED_CAUSE_ID = 543


class IntervalState(str, Enum):
    NONNEGATIVE = "nonnegative_interval"
    SIGNED_REVIEWED = "signed_lower_bound_reviewed"
    MISSING = "missing_observation"


@dataclass(frozen=True)
class IntervalAssessment:
    measurement: ResolvedMeasurement
    raw: RawEstimate
    state: IntervalState
    includes_zero: bool | None
    methodology_version: str = METHODOLOGY_VERSION
    evidence_reference: str = METHODOLOGY_EVIDENCE

    @property
    def authorizes_execution(self) -> bool:
        return False

    @property
    def authorizes_presentation(self) -> bool:
        return False


def assess_interval(row: SourceObservation, raw: RawEstimate) -> IntervalAssessment:
    """Assess raw values, never clip, impute, rescale, or authorize display.

    Only the exact reviewed dementia family, release and age-standardized
    schema may carry a signed lower bound. A negative point estimate and
    incomplete (rather than entirely missing) triples are separate blockers.
    Source authenticity and cell concordance are external prerequisites.
    """
    measurement = resolve_methodology_measurement(row)
    if type(raw) is not RawEstimate:
        raise ProvenanceError("RAW_ESTIMATE_REQUIRED")
    vals = (raw.value, raw.lower, raw.upper)
    if all(v is None for v in vals):
        return IntervalAssessment(measurement, raw, IntervalState.MISSING, None)
    if any(v is None for v in vals):
        raise ProvenanceError("INCOMPLETE_INTERVAL")
    if any(type(v) not in (int, float) for v in vals):
        raise ProvenanceError("INVALID_ESTIMATE")
    try:
        finite = all(isfinite(v) for v in vals)
    except OverflowError:
        finite = False
    v, lo, hi = vals
    if not finite or not lo <= v <= hi:
        raise ProvenanceError("INVALID_ESTIMATE")
    if v < 0:
        raise ProvenanceError("NEGATIVE_POINT_ESTIMATE_UNQUALIFIED")
    if measurement.definition.raw_unit is Unit.FRACTION and hi > 1:
        raise ProvenanceError("FRACTION_OUT_OF_RANGE")
    if lo < 0:
        if row.dataset not in (Dataset.BURDEN, Dataset.PAF) or row.cause_id != SIGNED_CAUSE_ID:
            raise ProvenanceError("SIGNED_INTERVAL_UNREVIEWED")
        state = IntervalState.SIGNED_REVIEWED
    else:
        state = IntervalState.NONNEGATIVE
    return IntervalAssessment(measurement, raw, state, lo <= 0 <= hi)
