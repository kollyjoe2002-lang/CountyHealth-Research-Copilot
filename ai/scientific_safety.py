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
