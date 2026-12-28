"""Presentation boundary for nonnegative YLL uncertainty intervals.

Source fidelity does not imply an interval is safe to interpret. Never modify
the estimate, clip an interval, or silently remove an affected cause.
"""
from math import isfinite

INTERVAL_WARNING = (
    "Results withheld: one or more source-reported YLL uncertainty intervals "
    "are missing, non-finite, negative or out of order. The original values "
    "are preserved; their scientific interpretation is not qualified."
)
COUNTY_RECORD_WARNING = (
    "County records are not necessarily independent IHME source locations. "
    "La Paz (04012) and Yuma (04027), Arizona, share IHME location 94063 "
    "and identical estimates in the 12 reviewed source partitions. "
    "Do not interpret county record counts as independent estimates."
)


def yll_interval_issue(frame):
    """Empty results are handled separately; nonempty interval frames fail closed."""
    if frame.empty:
        return None
    columns = ("yll_rate", "lower", "upper")
    if not all(c in frame.columns for c in columns):
        return INTERVAL_WARNING
    for triple in frame[list(columns)].itertuples(index=False, name=None):
        try:
            if any(isinstance(v, (bool, str)) for v in triple):
                return INTERVAL_WARNING
            v, lo, hi = map(float, triple)
            if not all(isfinite(x) for x in (v, lo, hi)) or not 0 <= lo <= v <= hi:
                return INTERVAL_WARNING
        except (TypeError, ValueError, OverflowError):
            return INTERVAL_WARNING
    return None

LONG_TERM_WITHHELD = (
    "Long-term cause change withheld: the related profile cause evidence "
    "has an unqualified interval and endpoint uncertainty is not projected."
)
PARTIAL_PROFILE = (
    "Partial county profile: only BMI indicators are presented. "
    "The entire leading-cause and long-term cause-change components are withheld; "
    "no replacement ranking, clipped interval or cause-change assertion is provided."
)


def bmi_interval_issue(frame):
    """Strict validation of the independent BMI component for partial disclosure."""
    columns = {"metric", "value", "lower", "upper"}
    warning = "BMI indicators withheld: the independent component is incomplete or invalid."
    if not columns <= set(frame) or len(frame) != 3:
        return warning
    if set(frame.metric) != {"mean bmi", "obesity", "overweight"}:
        return warning
    for metric, v, lo, hi in frame[["metric", "value", "lower", "upper"]].itertuples(index=False, name=None):
        try:
            if any(isinstance(x, (bool, str)) for x in (v, lo, hi)):
                return warning
            if not all(isfinite(float(x)) for x in (v, lo, hi)) or not 0 <= lo <= v <= hi:
                return warning
            if metric != "mean bmi" and hi > 1:
                return warning
        except (TypeError, ValueError, OverflowError):
            return warning
    return None
