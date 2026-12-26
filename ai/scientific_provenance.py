"""Legacy source boundary: no risk attribution or scale inferred from IDs."""
from __future__ import annotations
import re

IHME_PROVENANCE = (
    "IHME reported YLL rates: risk attribution, rate-unit scale and source release identity "
    "remain unverified. Values are on the source-reported scale; do not infer a rate denominator "
    "or a specific risk-factor contribution."
)
PLACES_HISTORY = (
    "CDC PLACES estimates for different measurement years are presented as separate observations. "
    "Release and measurement years are distinct; carry-forward values are not independent "
    "new observations. These estimates do not establish a temporal trend."
)


def includes_ihme(context):
    return context.get("evidence_domain", "IHME") in (None, "IHME", "PLACES_IHME")


def includes_places(context):
    return context.get("evidence_domain") in ("PLACES", "PLACES_IHME")


def is_places_history(context, intent):
    return includes_places(context) and getattr(intent, "value", intent) == "trend_comparison"


class ScientificLanguageError(ValueError):
    pass


def validate_scientific_language(text, *, places_history=False):
    from ai.multidimensional_evidence import validate_language
    try:
        validate_language(text)
    except ValueError as exc:
        raise ScientificLanguageError("Scientific language upgrades unknown source semantics or unsupported statistical claims.") from exc
    if places_history:
        # Conservative sentence-level defense; mixed-source directional prose is
        # withheld rather than attempting to infer which source a verb modifies.
        for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
            directional = re.search(
                r"\b(?:increas\w*|decreas\w*|improv\w*|worsen\w*|ris(?:e|es|ing|en)|rose|fell|fall\w*|declin\w*|grow\w*|grew|drop\w*|chang(?:e|ed|es|ing)|stable|unchanged|higher|lower|more|less|doubl\w*|halv\w*|reduc\w*|gain\w*|jump\w*|difference|percentage points|upward|downward)\b",
                sentence, re.I)
            if directional and (re.search(r"\b(?:PLACES|prevalence)\b", sentence, re.I)
                                or not re.search(r"\bIHME\b", sentence, re.I)):
                raise ScientificLanguageError("PLACES history requires neutral observation wording; any directional claim must explicitly identify IHME.")
