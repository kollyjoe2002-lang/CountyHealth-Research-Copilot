"""Non-authorizing exact row and BURDEN/PAF pair identity assessment.

A pair links two marginal source observations, not their posterior draws.
No division, multiplication, imputation, scaling, or total-burden estimate.
"""
from dataclasses import dataclass
from math import isclose, isfinite
import re

from ai.provenance_registry import Dataset, RawEstimate, SourceObservation, ProvenanceError
from ai.uncertainty_contract import IntervalAssessment, IntervalState, assess_interval
from ai.coverage_contract import partition_evidence

VERSION = "1.4-attribution-lineage.1"
SEX_IDS = {"Male": 1, "Female": 2, "Both": 3}


class LineageError(ValueError):
    pass


@dataclass(frozen=True)
class Cell:
    fips: str | None
    location_id: int
    location_name: str
    sex_id: int
    race_id: int
    source: SourceObservation
    raw: RawEstimate


@dataclass(frozen=True)
class PairAssessment:
    burden: IntervalAssessment
    paf: IntervalAssessment
    location_id: int
    fips: str | None

    @property
    def authorizes_execution(self):
        return False

    @property
    def authorizes_presentation(self):
        return False

    @property
    def authenticates_source(self):
        return False


def validate_cell(cell):
    if type(cell) is not Cell or type(cell.source) is not SourceObservation:
        raise LineageError("TYPED_CELL_REQUIRED")
    s = cell.source
    if s.dataset not in (Dataset.BURDEN, Dataset.PAF):
        raise LineageError("PAIR_DATASET_REQUIRED")
    if (type(cell.location_id) is not int or cell.location_id <= 0
            or not isinstance(cell.location_name, str) or not cell.location_name.strip()):
        raise LineageError("INVALID_LOCATION_IDENTITY")
    if cell.fips is None:
        if (cell.location_id, cell.location_name) != (102, "United States of America"):
            raise LineageError("INVALID_NATIONAL_CONTROL")
    elif (type(cell.fips) is not str or not re.fullmatch(r"[0-9]{5}", cell.fips)
            or cell.fips[:2] == "00" or cell.fips[2:] == "000" or cell.location_id == 102):
        raise LineageError("INVALID_COUNTY_KEY")
    if (type(cell.sex_id) is not int or SEX_IDS.get(s.sex_name) != cell.sex_id
            or type(cell.race_id) is not int or (cell.race_id, s.race_name) != (1, "Total")):
        raise LineageError("UNREVIEWED_POPULATION_IDENTITY")
    if partition_evidence(s.source_file).blocks_coverage:
        raise LineageError("SOURCE_PARTITION_COVERAGE_BLOCKED")
    try:
        return assess_interval(s, cell.raw)
    except ProvenanceError as exc:
        raise LineageError(str(exc)) from exc


def pair_key(cell):
    s = cell.source
    return (cell.fips, cell.location_id, cell.location_name, s.cause_id, s.cause_name,
            s.year, cell.sex_id, s.sex_name, cell.race_id, s.race_name,
            s.age_group_id, s.age_name)


def assess_pair(burden, paf):
    a, b = validate_cell(burden), validate_cell(paf)
    if (a.measurement.source.dataset, b.measurement.source.dataset) != (Dataset.BURDEN, Dataset.PAF):
        raise LineageError("PAIR_ORIENTATION_MISMATCH")
    if pair_key(burden) != pair_key(paf):
        raise LineageError("PAIR_CELL_IDENTITY_MISMATCH")
    if (a.measurement.filename_version != b.measurement.filename_version
            or a.measurement.definition.attribution != b.measurement.definition.attribution):
        raise LineageError("PAIR_RELEASE_OR_ATTRIBUTION_MISMATCH")
    if IntervalState.MISSING in (a.state, b.state):
        raise LineageError("PAIR_NUMERICAL_OBSERVATION_MISSING")
    return PairAssessment(a, b, burden.location_id, burden.fips)


def same_number(a, b):
    """Tolerance for representation only, never turn nonzero into zero."""
    return (type(a) in (int, float) and type(b) in (int, float)
            and isfinite(a) and isfinite(b) and (a == 0) == (b == 0)
            and isclose(a, b, rel_tol=1e-12, abs_tol=1e-12))


def compare_cell(actual, reference):
    """Compare exact typed identity and triple; missing never equals zero/NaN."""
    a, b = validate_cell(actual), validate_cell(reference)
    if (pair_key(actual), actual.source, a.state, a.includes_zero) != (pair_key(reference), reference.source, b.state, b.includes_zero):
        raise LineageError("SOURCE_CELL_IDENTITY_MISMATCH")
    if a.state is IntervalState.MISSING:
        return
    if not all(same_number(x, y)
               for x, y in zip((actual.raw.value, actual.raw.lower, actual.raw.upper),
                               (reference.raw.value, reference.raw.lower, reference.raw.upper), strict=True)):
        raise LineageError("SOURCE_TRIPLE_MISMATCH")
