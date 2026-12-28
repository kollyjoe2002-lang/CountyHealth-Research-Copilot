"""Request and route attribution boundary; not row-level provenance certification.

The reviewed IHME methodology targets non-optimal BMI-related YLLs. This
does not certify the warehouse projection, rate denominator, or a new
executable capability. Until that qualification, explicit risk-specific
requests cannot be fulfilled by the legacy, attribution-unknown route.
"""
from __future__ import annotations

import re

from ai.conversation_contracts import FailureReason as R

REQUEST_BASES = (None, "non_optimal_bmi", "total", "other_risk", "unsupported")
ROUTE_BASES = {
    "IHME": "ihme_yll_attribution_unverified",
    "PLACES": "places_prevalence",
    "PLACES_IHME": "places_prevalence_and_ihme_yll_attribution_unverified",
}
PROFILE_BASIS = "ihme_bmi_indicators_and_yll_attribution_unverified"
IHME_SCOPE = (
    "Reviewed IHME study target: YLLs from non-optimal BMI, not total disease YLLs. "
    "Warehouse attribution and rate-unit scale remain unverified."
)
_ROUTE_LABELS = {
    ROUTE_BASES["IHME"]: IHME_SCOPE,
    ROUTE_BASES["PLACES"]: "CDC PLACES prevalence (not YLL burden).",
    ROUTE_BASES["PLACES_IHME"]: "CDC PLACES prevalence; " + IHME_SCOPE,
    PROFILE_BASIS: "IHME BMI indicators and YLL route. " + IHME_SCOPE,
}

# One-way vetoes. Do not infer requested risk IDs or turn a risk word into
# a positive match. Bare 'all causes' and 'total population' are distinct.
_TOTAL = re.compile(
    r"\b(?:total|overall|unattributed|all[- ]risk(?:[- ]factor)?|all)\s+"
    r"(?:(?!population\b|residents?\b|cases?\b|causes?\b)[a-z-]+\s+){0,5}?"
    r"(?:burden|ylls?|years of life lost|deaths?|mortality)\b"
    r"|\b(?:regardless of|independent of|excluding|without|not due to|not attributable to)\s+(?:high |non[- ]optimal )?(?:bmi|body mass index|obesity)\b"
    r"|\b(?:bmi|body mass index)[- ]independent\b"
    r"|\b(?:all[- ]cause|all[- ]risk)\s+(?:mortality|deaths?|ylls?|burden)\b", re.I)
_ATTRIBUTION = re.compile(
    r"\battribut(?:able|ed|ion)\b|\b(?:risk[- ]specific|risk[- ]attributable|risk[- ]adjusted)\b"
    r"|\b(?:due to|caused by|ascribed to|linked to|from)\s+(?:high |non[- ]optimal )?(?:bmi|body mass index|obesity|overweight|smoking|tobacco|alcohol|hypertension|air pollution)\b"
    r"|\b(?:bmi|body mass index|obesity|overweight|smoking|tobacco|alcohol|hypertension|air pollution)[- ](?:related|associated)\s+(?:ylls?|burden|deaths?)\b"
    r"|\b(?:PAF|population attributable fraction|attributable fraction)\b"
    r"|\b(?:non[- ]optimal|high)\s+(?:BMI|body mass index)\s+(?:burden|ylls?)\b", re.I)


def validate_requested_basis(raw, requested):
    """Reject explicit attribution constraints before defaults or planned routes."""
    from ai.constraint_contract import ConstraintViolation
    if requested not in REQUEST_BASES or requested is not None or _TOTAL.search(raw) or _ATTRIBUTION.search(raw):
        raise ConstraintViolation(
            R.MEASURE_CONSTRAINT_UNSUPPORTED,
            "The requested measure or risk attribution is not qualified for this route. "
            "No total disease burden or risk-specific estimate was substituted.",
        )


def route_basis(intent, source):
    if intent == "county_profile" and source == "IHME":
        return PROFILE_BASIS
    return ROUTE_BASES[source]


def basis_label(basis):
    return _ROUTE_LABELS[basis]
