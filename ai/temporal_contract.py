"""Fail-closed temporal-role boundary for current research assistant routes.

A PLACES release is publication provenance, not the BRFSS measurement year.
No current assistant route binds a release/edition/vintage selector. These
checks veto unsupported constraints; they never infer an observation year,
select a different release, or activate a new capability.
"""
from __future__ import annotations

import re
import unicodedata

from ai.conversation_contracts import FailureReason as R

TEMPORAL_ROLES = (None, "observation_year", "measurement_year", "release_year", "unsupported")
ROUTE_TEMPORAL_ROLES = {"IHME": "observation_year", "PLACES": "measurement_year",
                        "PLACES_IHME": "aligned_observation_and_measurement_year"}
_BLOCKED_ROLES = ("release_year", "unsupported")

# Conservative one-way veto independent of the model's year or source output.
# A release requested even without a numeric year (e.g. latest release) is
# still a different selector. Negated/written-together cues also fail closed.
_RELEASE = re.compile(
    r"\b(?:releases?|released|releasing|releaseyear|publication(?:s|year)?|published|"
    r"publishing|editions?|vintages?|versions?|datasetversion|datarelease|"
    r"data\s+as\s+of|as\s+of\s+(?:the\s+)?(?:19|20)\d{2})\b"
    r"|(?<!\d)(?:19|20)\d{2}\s*[-_/]?\s*(?:release|edition|vintage|version)\b"
    r"|\b(?:release|edition|vintage|version)\s*[-_/]?\s*(?:19|20)\d{2}\b",
    re.I,
)
_BRFSS = re.compile(r"\bBRFSS\b", re.I)


def blocked_role(role):
    return role not in TEMPORAL_ROLES or role in _BLOCKED_ROLES


def validate_requested_time(raw, role=None, source=None):
    """Reject release or other unbound time roles before defaults or planning."""
    from ai.constraint_contract import ConstraintViolation
    normalized = unicodedata.normalize("NFKC", raw).replace("_", " ")
    if blocked_role(role) or _RELEASE.search(normalized):
        raise ConstraintViolation(
            R.RELEASE_TIME_CONSTRAINT_UNSUPPORTED,
            "A dataset release, publication, edition or vintage selection is not "
            "supported by the current analytical route. No observation or BRFSS "
            "measurement year was substituted for the requested release.",
        )
    if (role == "measurement_year" or _BRFSS.search(normalized)) and source not in (
        "PLACES", "PLACES_IHME"
    ):
        raise ConstraintViolation(
            R.TEMPORAL_CONSTRAINT_UNSUPPORTED,
            "The explicit BRFSS measurement-year constraint requires a PLACES route.",
        )
