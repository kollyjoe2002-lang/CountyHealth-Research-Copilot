from __future__ import annotations

from ai.models import (
    AnalysisIntent,
    AnalysisPlan,
    AnalysisStep,
    ClassifiedQuestion,
)


def _default_year(
    entities: dict[str, object],
) -> int:
    years = entities.get("years", [])

    if isinstance(years, list) and years:
        return int(max(years))

    return 2019


def _year_range(
    entities: dict[str, object],
) -> tuple[int, int]:
    years = entities.get("years", [])

    if isinstance(years, list):
        cleaned = sorted(
            {
                int(year)
                for year in years
            }
        )

        if len(cleaned) >= 2:
            return cleaned[0], cleaned[-1]

        if len(cleaned) == 1:
            return cleaned[0], 2019

    return 2000, 2019


def _demographic_groups(
    entities: dict[str, object],
) -> list[str]:
    groups = entities.get(
        "demographic_groups",
        [],
    )

    if not isinstance(groups, list):
        return []

    return [
        str(group)
        for group in groups
    ]


def build_analysis_plan(
    classified: ClassifiedQuestion,
) -> AnalysisPlan:
    """
    Convert a classified research question into a transparent
    sequence of approved analytical operations.
    """
    from ai.attribution_contract import validate_requested_basis
    from ai.constraint_contract import ConstraintViolation
    try:
        validate_requested_basis(classified.question.raw_text, classified.extracted_entities.get("requested_attribution"))
        from ai.temporal_contract import validate_requested_time
        validate_requested_time(classified.question.raw_text, classified.extracted_entities.get("requested_temporal_role"), classified.extracted_entities.get("evidence_domain"))
    except ConstraintViolation as exc:
        return AnalysisPlan(classified.question, classified.intent, [],
                            unresolved_items=[str(exc)], resolved_context={"failure_reason": exc.reason})
    if classified.extracted_entities.get("multidimensional_request") is not None:
        resolution = classified.extracted_entities["multidimensional_resolution"]
        from ai.multidimensional_integration import plan_function
        context = {"multidimensional": True, "resolved_query": resolution.query,
                   "interpreted_query": resolution.preview, "capability_decision": resolution.decision,
                   "availability_receipt": resolution.receipt, "failure_reason": resolution.failure_reason}
        steps = []
        if resolution.query is not None and resolution.receipt is not None:
            operation, function = plan_function(resolution.query)
            steps = [AnalysisStep(1, operation, function, {"query": resolution.query},
                                  "Execute the exact resolved multidimensional query under activation guard")]
        return AnalysisPlan(classified.question, classified.intent, steps,
                            list(resolution.query.assumptions) if resolution.query else [],
                            list(resolution.unresolved), context)

    from ai.constraint_contract import contract_for, assert_plan_bindings, ConstraintViolation
    try:
        # Recompute compatibility even when a caller supplies a contract.
        current_contract = contract_for(classified)
        contract = classified.constraint_contract or current_contract
        if (contract.intent, contract.source, contract.route) != (current_contract.intent, current_contract.source, current_contract.route) or {
            c.name: c.canonical for c in contract.constraints
        } != {c.name: c.canonical for c in current_contract.constraints}:
            from ai.conversation_contracts import FailureReason
            raise ConstraintViolation(FailureReason.UNCONSUMED_REQUEST_CONSTRAINT, "Classified constraints changed after binding.")
    except ConstraintViolation as exc:
        return AnalysisPlan(classified.question, classified.intent, [],
                            unresolved_items=[str(exc)], resolved_context={"failure_reason": exc.reason})

    intent = classified.intent
    entities = classified.extracted_entities
    evidence_domain = entities.get(
        "evidence_domain"
    )

    steps: list[AnalysisStep] = []
    assumptions: list[str] = []
    unresolved_items: list[str] = []

    if intent == AnalysisIntent.RURALITY_COMPARISON:
        year = _default_year(entities)

        steps.extend(
            [
                AnalysisStep(
                    step_number=1,
                    operation="places_ihme_rurality_comparison",
                    function_name=(
                        "get_places_ihme_rurality_comparison"
                    ),
                    parameters={
                        "places_measure_id": None,
                        "places_measurement_year": year,
                        "ihme_cause_id": None,
                        "ihme_year": year,
                    },
                    purpose=(
                        "Compare matched CDC PLACES prevalence and "
                        "IHME YLL-rate evidence across USDA RUCC "
                        "rurality groups."
                    ),
                ),
            ]
        )

    elif intent == AnalysisIntent.DEMOGRAPHIC_DISPARITY:
        groups = _demographic_groups(entities)
        dimension = entities.get("dimension")
        year = _default_year(entities)

        if dimension is None:
            if any(
                group in {
                    "Non-Latino, Black",
                    "Non-Latino, White",
                }
                for group in groups
            ):
                dimension = "Race / ethnicity"
                assumptions.append(
                    "Race / ethnicity was inferred from the named groups."
                )

        if len(groups) < 2:
            unresolved_items.append(
                "Two demographic groups must be identified."
            )

        if dimension is None:
            unresolved_items.append(
                "The demographic comparison dimension is unresolved."
            )

        if evidence_domain == "PLACES_IHME":
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_cause",
                        function_name="get_disparity_causes",
                        parameters={},
                        purpose=(
                            "Resolve the requested disease or cause "
                            "against the validated cause lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="resolve_groups",
                        function_name="get_disparity_groups",
                        parameters={
                            "dimension": dimension,
                        },
                        purpose=(
                            "Resolve the requested demographic groups "
                            "against the validated group lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation=(
                            "places_ihme_demographic_disparity_context"
                        ),
                        function_name=(
                            "get_places_ihme_demographic_disparity_context"
                        ),
                        parameters={
                            "dimension": dimension,
                            "group_a_id": None,
                            "group_b_id": None,
                            "places_measure_id": None,
                            "places_measurement_year": year,
                            "ihme_cause_id": None,
                            "ihme_year": year,
                        },
                        purpose=(
                            "Combine canonical CDC PLACES prevalence "
                            "context with IHME demographic YLL disparity "
                            "while preserving the evidence systems "
                            "separately."
                        ),
                    ),
                ]
            )

        else:
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_cause",
                        function_name="get_disparity_causes",
                        parameters={},
                        purpose=(
                            "Resolve the requested disease or cause "
                            "against the validated cause lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="resolve_groups",
                        function_name="get_disparity_groups",
                        parameters={
                            "dimension": dimension,
                        },
                        purpose=(
                            "Resolve the requested demographic groups "
                            "against the validated group lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation="county_disparity_ranking",
                        function_name="get_county_disparity_ranking",
                        parameters={
                            "cause_id": None,
                            "year": year,
                            "dimension": dimension,
                            "group_a_id": None,
                            "group_b_id": None,
                        },
                        purpose=(
                            "Calculate county-level signed and relative "
                            "disparity estimates."
                        ),
                    ),
                ]
            )

    elif intent == AnalysisIntent.TREND_COMPARISON:
        first_year, last_year = _year_range(
            entities
        )

        if evidence_domain == "PLACES_IHME":
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_counties",
                        function_name="get_counties",
                        parameters={},
                        purpose=(
                            "Resolve requested county names "
                            "and FIPS codes."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="resolve_cause",
                        function_name="get_causes",
                        parameters={},
                        purpose=(
                            "Resolve the requested IHME cause "
                            "against the validated cause lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation="places_ihme_county_trend",
                        function_name=(
                            "get_places_ihme_county_trend_context"
                        ),
                        parameters={
                            "fips": None,
                            "places_measure_id": None,
                            "ihme_cause_id": None,
                        },
                        purpose=(
                            "Retrieve CDC PLACES prevalence and "
                            "IHME YLL trends while preserving the "
                            "two evidence systems separately."
                        ),
                    ),
                    AnalysisStep(
                        step_number=4,
                        operation="restrict_analysis_year_range",
                        function_name=(
                            "filter_analysis_year_dataframe"
                        ),
                        parameters={
                            "first_year": first_year,
                            "last_year": last_year,
                        },
                        purpose=(
                            "Restrict the cross-source evidence "
                            "to the requested analysis-year period."
                        ),
                    ),
                ]
            )

        else:
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_counties",
                        function_name="get_counties",
                        parameters={},
                        purpose=(
                            "Resolve requested county names "
                            "and FIPS codes."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="resolve_cause",
                        function_name="get_causes",
                        parameters={},
                        purpose=(
                            "Resolve the requested cause against "
                            "the validated cause lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation="cause_trend",
                        function_name="get_cause_trend",
                        parameters={
                            "fips": None,
                            "cause_id": None,
                        },
                        purpose=(
                            "Retrieve the annual county cause trend."
                        ),
                    ),
                    AnalysisStep(
                        step_number=4,
                        operation="restrict_year_range",
                        function_name="filter_dataframe",
                        parameters={
                            "first_year": first_year,
                            "last_year": last_year,
                        },
                        purpose=(
                            "Restrict the evidence to the "
                            "requested period."
                        ),
                    ),
                ]
            )

    elif intent == AnalysisIntent.COUNTY_RANKING:
        year = _default_year(entities)

        steps.extend(
            [
                AnalysisStep(
                    step_number=1,
                    operation="resolve_cause",
                    function_name="get_causes",
                    parameters={},
                    purpose=(
                        "Resolve the requested cause."
                    ),
                ),
                AnalysisStep(
                    step_number=2,
                    operation="national_county_ranking",
                    function_name="get_county_ranking",
                    parameters={
                        "cause_id": None,
                        "year": year,
                    },
                    purpose=(
                        "Retrieve current-county national rankings."
                    ),
                ),
            ]
        )

    elif intent == AnalysisIntent.COUNTY_CAUSE_SNAPSHOT:
        year = _default_year(entities)

        if evidence_domain == "PLACES":
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_county",
                        function_name="get_counties",
                        parameters={},
                        purpose=(
                            "Resolve the requested county and FIPS code."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="places_county_measure_history",
                        function_name="get_places_county_measure_trend",
                        parameters={
                            "fips": None,
                            "measure_id": None,
                        },
                        purpose=(
                            "Retrieve the CDC PLACES history for the "
                            "resolved county and measure."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation="restrict_measurement_year",
                        function_name="filter_measurement_year_dataframe",
                        parameters={
                            "measurement_year": year,
                        },
                        purpose=(
                            "Restrict CDC PLACES evidence to the "
                            "requested BRFSS measurement year."
                        ),
                    ),
                ]
            )

        else:
            steps.extend(
                [
                    AnalysisStep(
                        step_number=1,
                        operation="resolve_county",
                        function_name="get_counties",
                        parameters={},
                        purpose=(
                            "Resolve the requested county and FIPS code."
                        ),
                    ),
                    AnalysisStep(
                        step_number=2,
                        operation="resolve_cause",
                        function_name="get_causes",
                        parameters={},
                        purpose=(
                            "Resolve the requested disease or cause against "
                            "the validated cause lookup."
                        ),
                    ),
                    AnalysisStep(
                        step_number=3,
                        operation="county_cause_snapshot",
                        function_name="get_county_cause_record",
                        parameters={
                            "fips": None,
                            "year": year,
                            "cause_id": None,
                        },
                        purpose=(
                            "Retrieve the validated county-year-cause burden "
                            "estimate and ranking context."
                        ),
                    ),
                ]
            )

    elif intent == AnalysisIntent.COUNTY_PROFILE:
        year = _default_year(entities)

        steps.extend(
            [
                AnalysisStep(
                    step_number=1,
                    operation="resolve_county",
                    function_name="get_counties",
                    parameters={},
                    purpose=(
                        "Resolve the requested county and FIPS code."
                    ),
                ),
                AnalysisStep(
                    step_number=2,
                    operation="bmi_summary",
                    function_name="get_bmi_summary",
                    parameters={
                        "fips": None,
                        "year": year,
                    },
                    purpose=(
                        "Retrieve mean BMI, overweight prevalence, "
                        "and obesity prevalence."
                    ),
                ),
                AnalysisStep(
                    step_number=3,
                    operation="top_causes",
                    function_name="get_top_causes",
                    parameters={
                        "fips": None,
                        "year": year,
                        "limit": 10,
                    },
                    purpose=(
                        "Retrieve the leading causes by reported IHME YLL rate."
                    ),
                ),
                AnalysisStep(
                    step_number=4,
                    operation="long_term_change",
                    function_name="get_long_term_change",
                    parameters={
                        "fips": None,
                    },
                    purpose=(
                        "Retrieve cause-specific long-term change."
                    ),
                ),
            ]
        )

    elif intent == AnalysisIntent.LONG_TERM_CHANGE:
        first_year, last_year = _year_range(
            entities
        )

        steps.extend(
            [
                AnalysisStep(
                    step_number=1,
                    operation="resolve_counties",
                    function_name="get_counties",
                    parameters={},
                    purpose=(
                        "Resolve the relevant county universe."
                    ),
                ),
                AnalysisStep(
                    step_number=2,
                    operation="long_term_change",
                    function_name="get_long_term_change",
                    parameters={
                        "fips": None,
                    },
                    purpose=(
                        "Retrieve long-term cause change for each county."
                    ),
                ),
                AnalysisStep(
                    step_number=3,
                    operation="compare_change",
                    function_name="aggregate_long_term_change",
                    parameters={
                        "first_year": first_year,
                        "last_year": last_year,
                    },
                    purpose=(
                        "Compare changes and identify improvement "
                        "or worsening."
                    ),
                ),
            ]
        )

    else:
        unresolved_items.append(
            "The question does not map to a supported analysis intent."
        )

    plan = AnalysisPlan(
    question=classified.question,
    intent=intent,
    steps=steps,
    assumptions=assumptions,
    unresolved_items=unresolved_items,
    resolved_context={
        "evidence_domain": evidence_domain,
        "measure_basis": contract.value("measure_basis"),
    },
)
    plan.constraint_contract = contract
    try:
        assert_plan_bindings(plan, contract)
    except ConstraintViolation as exc:
        plan.steps.clear()
        plan.unresolved_items.append(str(exc))
        plan.resolved_context["failure_reason"] = exc.reason
    return plan
