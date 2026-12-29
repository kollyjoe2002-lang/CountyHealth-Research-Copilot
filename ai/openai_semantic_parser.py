from __future__ import annotations

from ai.runtime_integrity import make_openai_client, record_event
from ai.temporal_contract import TEMPORAL_ROLES

import json
import re

from ai.constraint_contract import (
    DIRECTION_SCHEMA_VALUES, bare_profile_place_mention,
    direction_schema_instructions, normalize_direction, normalize_geographic_scope,
)

from ai.multidimensional_request import (
    MULTIDIMENSIONAL_SCHEMA, AMBIGUOUS_AGE, SEX_WORDS, RACE_WORDS, RURAL_WORDS,
    decode_multidimensional, normalize_multidimensional,
)

from ai.models import (
    AnalysisIntent,
    ResearchQuestion,
    SemanticAnalysisRequest,
)

try:
    from openai import OpenAI
except ModuleNotFoundError:  # pragma: no cover
    OpenAI = None


# Recover only a literal, exclusive, two-age-band comparison. No catalog
# values, subgroup defaults, or unsupported dimensions are inferred here.
_AGE_BAND = r"(\d{1,3})\s*(?:-|–|—|to)\s*(\d{1,3})"
_EXPLICIT_AGE_PAIR = re.compile(
    rf"\bbetween\s+ages?\s+{_AGE_BAND}\s+and\s+(?:ages?\s+)?{_AGE_BAND}\b",
    re.I,
)


def _canonical_age_group(label):
    match = re.fullmatch(rf"(?:ages?\s+)?{_AGE_BAND}", label.strip(), re.I)
    if match:
        low, high = map(int, match.groups())
        if 0 <= low < high <= 120:
            return f"{low}-{high}"
    return label


def _normalize_age_comparison(request):
    if request.intent is not AnalysisIntent.DEMOGRAPHIC_DISPARITY:
        return
    if request.demographic_dimension == "Age group" and request.multidimensional is None:
        request.demographic_groups = [
            _canonical_age_group(label) for label in request.demographic_groups
        ]
    raw = request.question.raw_text
    pair = _EXPLICIT_AGE_PAIR.search(raw)
    if (
        not pair or request.needs_clarification
        or request.evidence_domain not in {None, "IHME", "PLACES_IHME"}
        or re.search(SEX_WORDS + "|" + RACE_WORDS + "|" + RURAL_WORDS, raw, re.I)
        or re.search(AMBIGUOUS_AGE, raw, re.I)
        or re.search(r"\b(?:not|except|exclude|excluding|rather than|instead)\b", raw, re.I)
        or len(re.findall(_AGE_BAND, raw, re.I)) != 2
        or re.search(r"\b(?:age[ds]?|under|over)\s+\d+\b|\d{1,3}\s*\+",
                     raw[:pair.start()] + " " + raw[pair.end():], re.I)
    ):
        return
    a, b, c, d = map(int, pair.groups())
    if not (0 <= a < b <= 120 and 0 <= c < d <= 120 and (b < c or d < a)):
        return
    groups = [f"{a}-{b}", f"{c}-{d}"]
    # Never overwrite even a partial or competing legacy representation.
    if request.demographic_dimension is not None or request.demographic_groups:
        return
    md = request.multidimensional
    if md is not None:
        # Collapse only the exact same age-only comparison with no other
        # constraints. Keep any state, rurality, fixed filter, or mismatch.
        if (md.operation != "compare_groups" or md.comparison_dimension != "age"
                or any(getattr(md, field) is not None for field in (
                    "fixed_sex", "fixed_age", "fixed_race_ethnicity",
                    "rurality_grouping", "rurality_filter", "state_name"))
                or md.group_a is None or md.group_b is None):
            return
        for population, label in zip((md.group_a, md.group_b), groups):
            if (population.age is None or _canonical_age_group(population.age) != label
                    or any(getattr(population, field) is not None
                           for field in ("sex", "race_ethnicity", "rurality"))):
                return
        request.multidimensional = None
    request.demographic_dimension = "Age group"
    request.demographic_groups = groups


class SemanticParserError(RuntimeError):
    """
    Raised when semantic parsing cannot produce a valid
    structured analytical request.
    """


class OpenAISemanticParser:
    """
    Translate ordinary natural-language health questions into
    constrained analytical requests.

    This component performs no analytics, executes no SQL, and
    does not access the CountyHealth database.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-5.6",
    ) -> None:
        if OpenAI is None:
            raise SemanticParserError(
                "The openai package is not installed."
            )

        self.model = model
        self.client = make_openai_client(OpenAI, stage="semantic_parser", model=model)

    def parse(
        self,
        question: ResearchQuestion,
    ) -> SemanticAnalysisRequest:
        intent_values = [
            intent.value
            for intent in AnalysisIntent
        ]

        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "intent": {
                    "type": "string",
                    "enum": intent_values,
                },
                "confidence": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                },
                "county_name": {
                    "type": ["string", "null"],
                },
                "cause_name": {
                    "type": ["string", "null"],
                },
                "year": {
                    "type": ["integer", "null"],
                },
                "start_year": {
                    "type": ["integer", "null"],
                },
                "end_year": {
                    "type": ["integer", "null"],
                },
                "demographic_dimension": {
                    "type": ["string", "null"],
                    "enum": [
                        "Race / ethnicity",
                        "Sex",
                        "Age group",
                        None,
                    ],
                },
                "demographic_groups": {
                    "type": "array",
                    "items": {
                        "type": "string",
                    },
                },
                "direction": {
                    "type": ["string", "null"],
                    "enum": list(DIRECTION_SCHEMA_VALUES),
                },
                "geographic_scope": {
                    "type": ["string", "null"],
                },
                "requested_temporal_role": {
                    "type": ["string", "null"],
                    "enum": list(TEMPORAL_ROLES),
                },
                "requested_attribution": {
                    "type": ["string", "null"],
                    "enum": [None, "non_optimal_bmi", "total", "other_risk", "unsupported"],
                },
                "evidence_domain": {
                    "type": ["string", "null"],
                    "enum": [
                        "IHME",
                        "PLACES",
                        "PLACES_IHME",
                        None,
                    ],
                },
                "needs_clarification": {
                    "type": "boolean",
                },
                "clarification_question": {
                    "type": ["string", "null"],
                },
                "explanation": {
                    "type": "string",
                },
            },
            "required": [
                "intent",
                "confidence",
                "county_name",
                "cause_name",
                "year",
                "start_year",
                "end_year",
                "demographic_dimension",
                "demographic_groups",
                "direction",
                "geographic_scope",
                "evidence_domain",
                "requested_attribution",
                "requested_temporal_role",
                "needs_clarification",
                "clarification_question",
                "explanation",
            ],
        }

        schema["properties"]["multidimensional"] = MULTIDIMENSIONAL_SCHEMA
        schema["required"].append("multidimensional")

        instructions = """
You are the semantic parsing layer for EpiCounty, a
county-level public-health research system.

Your only task is to determine what analytical question the
user appears to be asking and return the required structured
representation.

You do not perform epidemiological analysis.
You do not calculate results.
You do not generate SQL.
You do not invent database identifiers.
You do not answer the research question.

Interpret ordinary conversational language, including
informal wording, abbreviations, incomplete sentences, and
questions written by users without epidemiology training.

Supported analytical intents:

county_profile:
A general overview of a particular county.

county_cause_snapshot:
The burden or status of a particular disease or cause in a
particular county at one point in time. If no year is stated,
leave year null.

trend_comparison:
How a particular disease or cause changes over time,
especially within a named county.

demographic_disparity:
Comparison of disease burden between demographic groups.

rurality_comparison:
Comparison of health measures or disease burden across rurality
groups such as metro, nonmetro adjacent, and nonmetro not adjacent.
Use this intent when the user asks how PLACES prevalence and/or IHME
burden differ by rurality, rural-urban status, metro status, or USDA RUCC.

county_ranking:
Questions asking which counties have the highest, lowest,
most, least, or otherwise ranked disease burden.

long_term_change:
Cross-county questions asking which counties improved,
worsened, increased, decreased, or changed most over a
long period.

unknown:
Use only when the analytical meaning genuinely cannot be
mapped to one of the supported intents.

Evidence domain:

Use "IHME" when the user explicitly asks about YLLs,
years of life lost, disease burden, burden estimates,
or IHME estimates.

Use "PLACES" when the user explicitly asks about
CDC PLACES, modeled prevalence, prevalence measures,
or PLACES indicators.

Use "PLACES_IHME" when the user explicitly asks to
relate, compare, contextualize, or jointly examine
PLACES prevalence with IHME disease burden.

For requested_temporal_role: use release_year for any requested data release, publication, edition, version or vintage (including latest release and exclusions); never treat its year as an observation/BRFSS measurement year. Use unsupported for other explicit non-observation time selectors or conflicting temporal roles. Use measurement_year for explicit BRFSS measurement years and observation_year for explicitly identified observation years. Use null for ordinary unqualified years or intervals. Preserve any release constraint even when a measurement year is also given.

For requested_attribution, preserve explicit risk-specific or total disease YLL/burden requests:
non_optimal_bmi for BMI-attributable burden, total for total or all-risk burden,
other_risk for another specified risk (including obesity-only), unsupported for PAF
or ambiguous risk attribution. Null for generic burden/YLL, BMI prevalence or mean BMI,
and PLACES prevalence; all causes and total population do not specify attribution.
Never convert an explicit attribution constraint to null.
Leave evidence_domain null when the user does not indicate
a specific evidence system.

Do not invent an evidence source merely because one source
could technically answer the question.

Important distinctions:

"Breast cancer in Milwaukee County, Wisconsin"
is county_cause_snapshot.

"Diabetes in Milwaukee County in 2019"
is county_cause_snapshot.

"Predict diabetes in Milwaukee County in 2035"
is unknown.

"What is the breast cancer burden in Milwaukee County?"
is county_cause_snapshot.

"How has breast cancer changed in Milwaukee County?"
is trend_comparison.

"How do CDC PLACES diabetes prevalence and IHME diabetes burden differ by rurality?"
is rurality_comparison.

"Which counties have the highest breast cancer burden?"
is county_ranking.

"Which counties improved most since 2000?"
is long_term_change.

"How is Milwaukee County doing?"
is county_profile.

"Compare breast cancer between Black and White people"
is demographic_disparity.

Evidence-domain examples:

"What was the diabetes YLL rate in Milwaukee County?"
uses evidence_domain = "IHME".

"What was the CDC PLACES diabetes prevalence in Milwaukee County?"
uses evidence_domain = "PLACES".

"How does CDC PLACES diabetes prevalence relate to IHME diabetes
burden in Milwaukee County?"
uses evidence_domain = "PLACES_IHME".

"Compare CDC PLACES diabetes prevalence and IHME diabetes burden across rural and metro counties"
uses evidence_domain = "PLACES_IHME".

"How has diabetes changed in Milwaukee County?"
leaves evidence_domain null unless the user explicitly names
or strongly indicates an evidence system.

Extract what the user actually said. Do not invent a county,
cause, year, demographic group, direction, geographic scope,
or evidence domain that was not expressed or strongly implied.

For a bare place in a profile question (for example, "What about Milwaukee?"),
retain the literal place mention in county_name even if a city/county or state
clarification is needed. Do not invent a state or a county suffix. Ask for
clarification if ambiguous; never discard the location just because it is unresolved.

Direction is an intent-specific descriptive emphasis, not a filter.
For an ordinary ranking with no specified direction use null or "rank".
For a neutral trend question (how something changed over time) use null or
"change"; do not infer increase or decrease. For demographic comparisons, use
"higher" or "lower" for explicit more/less comparisons, or "compare" or
"difference" for an unordered comparison. For rurality comparisons use
"compare" or null. Use null when no direction is requested.
If a requested selection, subset, or direction is unsupported, use "unsupported"
rather than null or a different supported direction. Never invent or discard
filters, ranking subsets, or selections to satisfy the enum. This field does not
authorize causal, statistical significance, or individual-risk claims.

If the question is understandable but important information
is genuinely missing, set needs_clarification to true and
provide one short clarification question.

Unsupported analytical operations:

Forecasting, prediction, projection, causal inference, statistical
significance testing, hypothesis testing, and other analytical
operations that are not represented by the supported intents must
return intent = "unknown".

Do not reinterpret or downgrade an unsupported analytical operation
into a supported descriptive one merely because the question also
mentions a county, cause, year, or demographic group.

Examples:

"Predict diabetes rates in Milwaukee County in 2035"
→ unknown

"Forecast breast cancer burden in Albany County next year"
→ unknown

"What will stroke rates be in 2030?"
→ unknown

"Did obesity cause the diabetes increase?"
→ unknown

"Is the Black-White difference statistically significant?"
→ unknown

A future year does not automatically make a question a snapshot.
If the user asks what will happen, requests a prediction, forecast,
projection, or future estimate, use unknown.

The parser may recognize requests that the downstream
analytical engine cannot currently execute. Do not distort
the user's meaning merely to fit available capabilities.

When demographic_dimension is present, use only these exact values:

Race / ethnicity
Sex
Age group

For a single age disparity, use demographic_dimension="Age group" and
exactly two demographic_groups in the form ["60-64", "80-84"] for the
literal age ranges the researcher named. Comparing sources does not add a
population dimension. For cross-source disparity, the groups describe
the IHME YLL comparison, not subgroup PLACES prevalence; cause_name
should identify the requested IHME cause, not a combined source label.
Use multidimensional=null unless independent population constraints exist.

Use geographic_scope only for a geographic scope that is
analytically broader than a specifically named county, such
as a state, region, or national scope.
For the unrestricted U.S. county universe, use exactly "United States"
(including "the nation", nationwide and across U.S. counties). Do not
populate county_name with a national label. If no scope is given use null.
Preserve explicit states, regions, foreign geographies, exclusions and
other narrower scopes as written; never substitute "United States".

If a county is named and the state appears only as part of
that county's name, do not separately populate
geographic_scope with that state.
"""

        instructions += """

For compound sex/age questions, sex/rurality or age/rurality questions, populate
multidimensional with independent fixed filters and structured group_a/group_b.
Use comparison_dimension sex, age, race_ethnicity, rurality or multiple.
Never put 'women ages 40-44' in one label: fixed_sex=Female, group_a.age=40-44,
group_b.age=60-64. For women versus men at 60-64, fixed_age=60-64 and sex groups.
For Black women versus White men, retain BOTH changing sex and race fields.
Use summarize_by_rurality for fixed female/male/age populations across RUCC.
For an unrestricted fixed-population summary across rural and metropolitan
counties or by rurality, use summarize_by_rurality, rucc_adjacency,
comparison_dimension=null, group_a=null, group_b=null and rurality_filter=null.
The planned RUCC adjacency summary has Metro, Nonmetro adjacent and Nonmetro
not adjacent groups; it does not produce a binary metro/nonmetro estimate.
Use a rurality_filter only for an explicitly requested within-group restriction.
Preserve explicit binary grouping, exclusions and additional population
constraints; never convert them to an unrestricted summary.
Retain rurality and county/state scope even if the combination is unsupported.
Omit unstated fixed population totals, standardized age basis and years (null).
RUCC 2023 is a classification timestamp, not a health observation year; do not
put it in year unless the researcher separately requests that health year.
Deterministic policy alone supplies any capability-specific defaults.
Do not invent demographic IDs, function names, database paths or activation flags.
When multidimensional is populated, leave legacy demographic_dimension null
and demographic_groups empty; do not provide competing population encodings.
Use multidimensional=null for legacy one-dimension comparisons or unstratified
PLACES-IHME rurality questions. An understood new shape is NOT executable.
"""

        instructions += "\nAllowed direction values by intent:\n" + direction_schema_instructions()
        instructions += "\nFor other intents use null if no direction is requested or unsupported if it cannot be represented.\n"

        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=instructions,
                input=question.raw_text,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "epicounty_semantic_request",
                        "strict": True,
                        "schema": schema,
                    }
                },
            )

            record_event("semantic_parser", model=self.model, response=response)
            parsed = json.loads(
                response.output_text
            )

            # Enforce explicit evidence-system cues deterministically.
            # The model still determines semantic intent and entities;
            # this normalization only applies the documented evidence
            # domain contract when the model leaves it null.
            evidence_domain = parsed["evidence_domain"]

            if evidence_domain is None:
                raw = question.raw_text.casefold()

                places_cue = (
                    "places" in raw
                    or "prevalence" in raw
                    or "modeled prevalence" in raw
                )

                ihme_cue = (
                    "ihme" in raw
                    or "yll" in raw
                    or "years of life lost" in raw
                    or "burden" in raw
                )

                if places_cue and ihme_cue:
                    evidence_domain = "PLACES_IHME"
                elif places_cue:
                    evidence_domain = "PLACES"
                elif ihme_cue:
                    evidence_domain = "IHME"

        except Exception as exc:
            record_event("semantic_parser", model=self.model, error=exc)
            raise SemanticParserError(
                "Semantic parsing failed."
            ) from exc

        try:
            intent = AnalysisIntent(
                parsed["intent"]
            )

            request = SemanticAnalysisRequest(
                question=question,
                intent=intent,
                multidimensional=decode_multidimensional(
                    parsed.get("multidimensional")
                ),
                confidence=float(
                    parsed["confidence"]
                ),
                county_name=parsed["county_name"],
                cause_name=parsed["cause_name"],
                year=parsed["year"],
                start_year=parsed["start_year"],
                end_year=parsed["end_year"],
                demographic_dimension=(
                    parsed["demographic_dimension"]
                ),
                demographic_groups=list(
                    parsed["demographic_groups"]
                ),
                direction=normalize_direction(intent, parsed["direction"]),
                requested_attribution=parsed.get("requested_attribution"),
                requested_temporal_role=parsed.get("requested_temporal_role"),
                geographic_scope=(
                    normalize_geographic_scope(parsed["geographic_scope"])
                    if parsed.get("multidimensional") is None
                    else parsed["geographic_scope"]
                ),
                evidence_domain=(
                    evidence_domain
                ),
                needs_clarification=bool(
                    parsed["needs_clarification"]
                ),
                clarification_question=(
                    parsed["clarification_question"]
                ),
                explanation=parsed["explanation"],
            )

            _normalize_age_comparison(request)

            # A model-classified profile can retain a literal unresolved place
            # mention, but this fallback must never resolve a city to a county.
            mention = bare_profile_place_mention(question.raw_text)
            if (mention and request.intent is AnalysisIntent.COUNTY_PROFILE
                    and not request.cause_name
                    and not request.geographic_scope and request.multidimensional is None):
                request.county_name = mention
                request.needs_clarification = True
                request.clarification_question = "Which county and state do you mean?"

            clarification = (
                request.clarification_question or ""
            ).casefold()

            geography_clarification = any(
                token in clarification
                for token in (
                    "county",
                    "state",
                    "geographic",
                    "geography",
                    "area",
                    "region",
                )
            )

            if (
                request.multidimensional is not None
                and request.needs_clarification
                and geography_clarification
                and request.county_name is None
                and request.geographic_scope is None
                and request.multidimensional.state_name is None
            ):
                try:
                    normalize_multidimensional(request)
                except Exception:
                    pass
                else:
                    request.needs_clarification = False
                    request.clarification_question = None

            return request

        except Exception as exc:
            record_event("semantic_parser", model=self.model, error=exc)
            raise SemanticParserError(
                "Semantic parser returned an invalid "
                "structured request."
            ) from exc