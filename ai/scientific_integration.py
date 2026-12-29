"""Packet 4: conservative scientific diagnostics bound to executed evidence.

Only the snapshot SQL projects raw IHME lineage. Other existing routes retain
their V1.3.1 safety boundary; neither returned rows nor a declared singleton
certify a national universe, source authenticity, or an activation decision.
"""
from math import isclose, isfinite
import re


from ai.constraint_contract import ConstraintViolation
from ai.scientific_safety import yll_interval_issue, COUNTY_RECORD_WARNING, INTERVAL_WARNING
from ai.conversation_contracts import FailureReason as R
from ai.coverage_contract import (
    CountyCell, CountyKey, CountyScope, CoverageError, CoverageStatus,
    ScopeKind, assess_county_coverage, partition_evidence,
)
from ai.provenance_registry import (
    Dataset, ProvenanceError, RawEstimate, SourceObservation,
    diagnostic_preview,
)

_RAW = ("source_file", "location_id", "cause_name", "sex_name", "race_name",
        "age_group_id", "age_name", "measure_id", "measure_name", "metric_id",
        "metric_name", "value", "lower", "upper")
_COLUMNS = {"scientific_" + k for k in _RAW}
_UNREVIEWED = {"UNREVIEWED_CAUSE", "UNREVIEWED_FILENAME_VERSION",
               "UNREVIEWED_SOURCE_FAMILY", "UNREVIEWED_AGE_BASIS"}


def _stop(message):
    raise ConstraintViolation(R.EVIDENCE_CONSTRAINT_MISMATCH, message)


def _snapshot(frame):
    present = _COLUMNS.intersection(frame.columns)
    if not present:
        return {"source_lineage": "not projected; scientific identity unverified",
                "source_coverage": "not established"}
    if present != _COLUMNS or len(frame) != 1:
        _stop("Snapshot source-lineage projection is incomplete or ambiguous.")
    r = frame.iloc[0]
    if r[list(_COLUMNS)].isna().any() or "location_id" not in r:
        _stop("No complete original source row matches the executed snapshot.")
    def raw(name):
        return r["scientific_" + name]
    def integer(value):
        # DuckDB nullable numeric projection may represent IDs as floats.
        try:
            if isinstance(value, (str, bool)) or not isfinite(float(value)) or int(value) != value:
                _stop("Snapshot source identity is invalid.")
            return int(value)
        except (ValueError, TypeError, OverflowError):
            _stop("Snapshot source identity is invalid.")
    if integer(raw("location_id")) != integer(r.location_id):
        _stop("Snapshot source location disagrees with the executed location.")
    if (raw("sex_name"), raw("race_name"), integer(raw("age_group_id")),
        raw("age_name"), integer(raw("measure_id")), raw("measure_name"),
        integer(raw("metric_id")), raw("metric_name")) != (
            "Both", "Total", 38, "20 plus, age standardized", 4,
            "YLLs (Years of Life Lost)", 3, "Rate"):
        _stop("Snapshot source population or measure disagrees with the executed basis.")
    try:
        vals = tuple(float(raw(k)) for k in ("value", "lower", "upper"))
        estimates = tuple(float(r[k]) for k in ("yll_rate", "lower", "upper"))
    except (TypeError, ValueError, KeyError, OverflowError):
        _stop("Snapshot value or uncertainty bounds are not numeric.")
    if (not all(isfinite(v) for v in vals) or not 0 <= vals[1] <= vals[0] <= vals[2]
            or any(not isclose(v, k, rel_tol=1e-12, abs_tol=1e-12)
                   for v, k in zip(vals, estimates))):
        _stop("Snapshot value or uncertainty bounds disagree with the original row.")
    source_file = raw("source_file")
    if not isinstance(source_file, str) or not re.fullmatch(r"[A-Z0-9_]+\.CSV", source_file):
        _stop("Snapshot source filename is invalid.")
    partition = partition_evidence(source_file)
    if partition.blocks_coverage:
        raise ConstraintViolation(R.DATA_UNAVAILABLE,
                                  "Snapshot source partition has a known historical coverage anomaly.")
    source = SourceObservation(source_file, Dataset.BURDEN, integer(r.year),
                               raw("sex_name"), raw("race_name"), integer(raw("age_group_id")),
                               raw("age_name"), integer(raw("measure_id")), raw("measure_name"),
                               integer(raw("metric_id")), raw("metric_name"),
                               cause_id=integer(r.cause_id), cause_name=raw("cause_name"))
    result = {"source_lineage": "one original warehouse row matches estimate and bounds",
              "source_file": source_file, "source_partition_review": partition.state.value,
              "source_population": "Both; Total; age group 38 (20 plus, age standardized)",
              "source_measure": "YLLs (Years of Life Lost); Rate; source-reported scale",
              "source_coverage": "not established"}
    try:
        preview = diagnostic_preview(source, RawEstimate(*vals))
    except ProvenanceError as exc:
        if str(exc) not in _UNREVIEWED:
            _stop("Snapshot source does not match the scientific registry contract.")
        result["scientific_registry_review"] = "unreviewed identity; no unit or attribution upgrade"
        return result
    key = CountyKey(str(r.fips), integer(r.location_id))
    # The singleton is declared by the executed snapshot, not an independently
    # certified geography universe. Do not use this as rank-denominator evidence.
    scope = CountyScope(ScopeKind.COUNTY_SET, "warehouse current-county route; vintage not independently certified",
                        "executed snapshot key", (key,))
    try:
        coverage = assess_county_coverage(scope, source, (CountyCell(key, source, RawEstimate(*vals)),))
    except CoverageError:
        _stop("Snapshot source county identity is invalid.")
    if coverage.status is not CoverageStatus.EXACT_DECLARED_SCOPE:
        _stop("Snapshot failed its declared singleton coverage check.")
    result.update(scientific_registry_review=preview.review.value + "; diagnostic only",
                  source_coverage="exact declared singleton only; geographic universe not certified",
                  registry_evidence=preview.measurement.evidence_reference,
                  registry_version=preview.measurement.registry_version)
    return result


def review_observations(item):
    """Return deterministic strings, not estimates or execution authorization."""
    fn, df, p = item.source_function, item.data, item.parameters
    if fn == "get_county_cause_record":
        result = _snapshot(df)
        from ai.scientific_presentation import ranking_metadata, projected_interval_issue
        issue = projected_interval_issue(df, ("yll_rate", "lower", "upper"))
        if issue:
            _stop(issue)
        try:
            result.update(ranking_metadata(df, snapshot=True))
        except ValueError as exc:
            _stop(str(exc))
        return result
    if fn == "get_top_causes":
        issue = yll_interval_issue(df)
        if issue:
            _stop(issue)
    from ai.scientific_presentation import projected_interval_issue
    triplets = {
        "get_cause_trend": (("yll_rate", "lower", "upper"),),
        "get_county_ranking": (("yll_rate", "lower", "upper"),),
        "get_county_disparity_ranking": tuple((f"group_{g}_value", f"group_{g}_lower", f"group_{g}_upper") for g in ("a", "b")),
        "get_places_ihme_county_trend_context": (("ihme_yll_rate", "ihme_yll_lower", "ihme_yll_upper"),),
        "get_places_ihme_demographic_disparity_context": tuple((f"group_{g}_yll_rate", f"group_{g}_yll_lower", f"group_{g}_yll_upper") for g in ("a", "b")),
    }
    for columns in triplets.get(fn, ()):
        # The mixed-source trend API always projects the entire IHME triple.
        # Do not treat a missing/renamed projection as an interval-free route.
        # Empty evidence is rejected by the execution identity verifier.
        if fn == "get_places_ihme_county_trend_context" and not df.empty:
            if (not set(columns) <= set(df) or df.columns.duplicated().any()
                    or {"ihme_lower", "ihme_upper"}.intersection(df.columns)):
                _stop(INTERVAL_WARNING)
        issue = projected_interval_issue(df, columns)
        if issue:
            _stop(issue)
    status = {"source_lineage": "not projected; scientific identity unverified"}
    if fn == "get_cause_trend":
        years = set(range(int(p["first_year"]), int(p["last_year"]) + 1))
        observed = {int(y) for y in df.loc[df.yll_rate.notna(), "year"]}
        missing = sorted(years - observed)
        status.update(source_coverage="observed years only; source comparability not certified",
                      missing_estimate_years=", ".join(map(str, missing)) if missing else "none in executed interval")
    elif fn == "get_places_ihme_county_trend_context":
        status.update(source_coverage="source-specific observed years only; comparability not certified")
    elif fn in {"get_county_ranking", "get_county_disparity_ranking",
                "get_places_ihme_demographic_disparity_context", "get_places_ihme_rurality_comparison"}:
        status.update(source_coverage="returned eligible observations only; geographic universe not certified")
        status["geographic_independence"] = COUNTY_RECORD_WARNING
        if fn == "get_county_ranking":
            from ai.scientific_presentation import ranking_metadata
            try:
                status.update(ranking_metadata(df))
            except ValueError as exc:
                _stop(str(exc))
        elif "counties_with_estimate" in df:
            counts = df.counties_with_estimate.dropna().unique()
            status["warehouse_rank_denominator"] = (str(counts[0]) if len(counts) == 1
                                                    else "inconsistent or absent")
    elif fn in {"get_bmi_summary", "get_top_causes", "get_long_term_change"}:
        status.update(source_coverage="returned profile components only; complete source coverage not established")
    elif fn == "get_places_county_measure_trend":
        status.update(source_coverage="returned measurement-year observations only; comparability not certified")
    else:
        _stop("No scientific review mapping for the executed route.")
    return status
