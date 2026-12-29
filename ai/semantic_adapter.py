from __future__ import annotations

from ai.models import (
    ClassifiedQuestion,
    SemanticAnalysisRequest,
)


def semantic_request_to_classified(
    request: SemanticAnalysisRequest,
    *, original_request: SemanticAnalysisRequest | None = None,
) -> ClassifiedQuestion:
    """
    Convert a validated semantic interpretation into the existing
    ClassifiedQuestion contract used by the deterministic planner.

    This adapter performs no analytics and does not access the database.
    """

    from ai.attribution_contract import validate_requested_basis
    for candidate in (request, original_request):
        if candidate is not None:
            validate_requested_basis(candidate.question.raw_text, candidate.requested_attribution)
            from ai.temporal_contract import validate_requested_time
            validate_requested_time(candidate.question.raw_text, candidate.requested_temporal_role, candidate.evidence_domain)
    entities: dict[str, object] = {}

    if request.multidimensional is not None:
        entities["multidimensional_request"] = request.multidimensional

    years: list[int] = []

    if request.year is not None:
        years.append(int(request.year))

    if request.start_year is not None:
        years.append(int(request.start_year))

    if request.end_year is not None:
        years.append(int(request.end_year))

    entities["years"] = sorted(
        set(years)
    )

    if request.county_name:
        entities[
            "semantic_county_name"
        ] = request.county_name

    if request.cause_name:
        entities[
            "semantic_cause_name"
        ] = request.cause_name

    if request.demographic_dimension:
        entities[
            "dimension"
        ] = request.demographic_dimension

    if request.demographic_groups:
        entities[
            "demographic_groups"
        ] = list(
            request.demographic_groups
        )

    if request.requested_temporal_role is not None:
        entities["requested_temporal_role"] = request.requested_temporal_role

    if request.requested_attribution is not None:
        entities["requested_attribution"] = request.requested_attribution

    if request.direction:
        entities[
            "direction"
        ] = request.direction

    if request.geographic_scope:
        entities[
            "geographic_scope"
        ] = request.geographic_scope

    if request.evidence_domain:
        entities[
            "evidence_domain"
        ] = request.evidence_domain

    classified = ClassifiedQuestion(
        question=request.question,
        intent=request.intent,
        confidence=request.confidence,
        extracted_entities=entities,
        explanation=(
            "LLM semantic routing: "
            + request.explanation
        ),
    )

    if request.multidimensional is None:
        from ai.constraint_contract import contract_for, check_semantic
        check_semantic(original_request or request)
        classified.constraint_contract = contract_for(classified, original=original_request or request)
    return classified
