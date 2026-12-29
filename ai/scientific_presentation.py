"""Presentation-only contract for the reviewed IHME methodology and sampled audit.

No execution authorization, source authentication, unit conversion, or raw
warehouse changes. Historical audit metadata must never stand in for a
current result's numerical lineage or geographic denominator.
"""
from math import isfinite

from ai.provenance_registry import STUDY_DOI

VERSION = "1.4-scientific-presentation.1"
AUDIT_CANDIDATE = "24a718e6800ab9f847b8c99c32ddb94209294d56"
AUDIT_SHA256 = "afefe3d242ad1ca340e7368b0396b67eecf6e9e8e16b0805b65bbadcdf24a323"
STUDY_SCOPE = (
    f"Reviewed IHME study (DOI {STUDY_DOI}): YLLs from non-optimal BMI, "
    "not total disease YLLs. The study definition does not certify the current result."
)
SAMPLE_SCOPE = (
    "The historical Packet 3 audit matched 46 source records (23 BURDEN/PAF pairs) "
    "and selected analytical projections. It did not certify all records, "
    "external source authenticity, or independent geographic estimation units."
)
MEASURE_SCOPE = (
    "IHME reported YLL rates: risk attribution, rate-unit scale and source release identity "
    "remain unverified for the current result. Values are on the source-reported scale; "
    "no total disease YLL estimate or PAF is calculated by this route. Do not infer "
    "a rate denominator or a specific risk-factor contribution."
)
FIGURE_SCOPE = (
    "IHME reported scale; reviewed study targets YLLs from non-optimal BMI, not total YLLs.\n"
    "Sampled lineage only; current result attribution and rate-unit scale unverified."
)
RANK_SCOPE = (
    "County-record competition rank; tied estimates share a rank. Display order "
    "is a separate FIPS-ordered position within ties. County records are not "
    "independent estimation units; the external geographic universe is not certified."
)
RANK_UNAVAILABLE = "Warehouse ranking denominator not established from returned metadata."
BMI_SCOPE = (
    "BMI indicators are distinct from YLL rates and PAF; no cause-specific burden "
    "is calculated from these indicators. Source population and thresholds retain "
    "their existing review limitations."
)
YLL_ROUTES = frozenset({
    "get_top_causes", "get_long_term_change", "get_county_cause_record",
    "get_cause_trend", "get_county_ranking", "get_county_disparity_ranking",
    "get_places_ihme_county_trend_context",
    "get_places_ihme_demographic_disparity_context",
    "get_places_ihme_rurality_comparison",
})


def _positive_integer(value):
    # NumPy scalar types are common in Pandas; reject text and booleans.
    try:
        return (not isinstance(value, (str, bool)) and type(value).__name__ != "bool_"
                and isfinite(float(value)) and int(value) == value and int(value) > 0)
    except (TypeError, ValueError, OverflowError):
        return False


def ranking_metadata(frame, *, snapshot=False):
    """Read current returned rank metadata, never reuse a historical count.

    The actual national route returns the full eligible warehouse result.
    A subset/legacy frame cannot establish complete competition-rank fidelity.
    """
    if "counties_with_estimate" not in frame or frame.empty:
        return {"rank_scope": RANK_UNAVAILABLE}
    counts = frame["counties_with_estimate"].tolist()
    ranks = frame["national_county_rank"].tolist() if "national_county_rank" in frame else []
    if (not all(_positive_integer(v) for v in counts + ranks)
            or len(set(counts)) != 1 or any(r > counts[0] for r in ranks)
            or len(frame) > counts[0]):
        raise ValueError("Inconsistent warehouse ranking metadata.")
    denominator = int(counts[0])
    metadata = {
        "warehouse_rank_denominator": str(denominator),
        "rank_scope": RANK_SCOPE,
        "rank_coverage": ("snapshot; warehouse-reported denominator only" if snapshot else
                          "returned subset; full ordering not rechecked"),
    }
    if not ranks:
        metadata["rank_coverage"] = "warehouse-reported denominator only; rank not projected"
        return metadata
    if snapshot:
        return metadata
    required = {"national_display_order", "fips", "yll_rate"}
    if len(frame) == denominator:
        if not required <= set(frame):
            metadata["rank_coverage"] = "rank/display-order fields incomplete; full ordering not rechecked"
            return metadata
        rows = list(frame[["yll_rate", "fips", "national_county_rank",
                           "national_display_order"]].itertuples(index=False, name=None))
        try:
            if (not all(not isinstance(value, (str, bool)) and type(value).__name__ != "bool_"
                        and isfinite(value) and isinstance(fips, str) and len(fips) == 5
                        and fips.isascii() and fips.isdigit() for value, fips, _, _ in rows)
                    or len({row[1] for row in rows}) != len(rows)):
                raise ValueError("Invalid or duplicate warehouse ranking key/estimate.")
            rows.sort(key=lambda row: (-row[0], row[1]))
        except (TypeError, OverflowError) as exc:
            raise ValueError("Invalid warehouse ranking projection.") from exc
        previous = None
        expected_rank = 0
        for i, (value, _, rank, order) in enumerate(rows, 1):
            if not isfinite(value):
                raise ValueError("Nonfinite warehouse ranking estimate.")
            if i == 1 or value != previous:
                expected_rank = i
            if rank != expected_rank or not _positive_integer(order) or order != i:
                raise ValueError("Warehouse competition rank or display order mismatch.")
            previous = value
        metadata["rank_coverage"] = "all returned eligible warehouse records; competition ranks rechecked"
    return metadata


def rank_note(frame, *, snapshot=False):
    metadata = ranking_metadata(frame, snapshot=snapshot)
    denom = metadata.get("warehouse_rank_denominator")
    if denom is None:
        return RANK_UNAVAILABLE + " " + RANK_SCOPE
    return (f"Warehouse ranking denominator: {int(denom):,} county records. "
            f"Returned evidence rows: {len(frame):,}. {metadata['rank_coverage']}. {RANK_SCOPE}")


def item_notes(item):
    if getattr(item, "withheld", None) is not None:
        return ()
    fn = item.source_function
    if fn == "get_bmi_summary":
        return (BMI_SCOPE,)
    if fn not in YLL_ROUTES:
        return ()
    notes = [STUDY_SCOPE, MEASURE_SCOPE]
    if fn in {"get_county_ranking", "get_county_cause_record"}:
        notes.append(rank_note(item.data, snapshot=fn == "get_county_cause_record"))
    elif fn in {"get_county_disparity_ranking", "get_places_ihme_demographic_disparity_context",
                "get_places_ihme_rurality_comparison", "get_top_causes"}:
        notes.append("County records are not independent estimation units; geographic coverage is not certified.")
    return tuple(notes)


def projected_interval_issue(frame, columns):
    """Validate projected triplets, preserving entirely missing observations.

    No bounds projected means no assertion about interval validity. A partial,
    signed, or invalid numeric triplet is not authorized for display.
    """
    import pandas as pd
    from ai.scientific_safety import INTERVAL_WARNING
    point, lower, upper = columns
    if not {lower, upper}.intersection(frame.columns):
        return None
    if not set(columns) <= set(frame):
        return INTERVAL_WARNING
    for triple in frame[list(columns)].itertuples(index=False, name=None):
        if all(pd.isna(v) for v in triple):
            continue
        try:
            if (any(isinstance(v, (str, bool)) or type(v).__name__ == "bool_" for v in triple)
                    or not all(isfinite(v) for v in triple)
                    or not 0 <= triple[1] <= triple[0] <= triple[2]):
                return INTERVAL_WARNING
        except (TypeError, ValueError, OverflowError):
            return INTERVAL_WARNING
    return None


def ihme_csv(frame, *, component="YLL"):
    """Self-describing non-mutating CSV for existing IHME page downloads."""
    notes = BMI_SCOPE if component == "BMI" else STUDY_SCOPE + " " + MEASURE_SCOPE + " County records are not independent estimation units."
    column = "epicounty_scientific_scope"
    if column in frame:
        raise ValueError("Reserved presentation metadata column already exists.")
    return frame.assign(**{column: notes}).to_csv(index=False).encode("utf-8")
