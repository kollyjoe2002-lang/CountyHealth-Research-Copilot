"""Fail-closed legacy assistant request-to-plan contract (Packet 1).

This is a structural binding check, not a data-availability or result receipt.
Catalog resolution remains responsible for IDs; Packet 2 will validate returned
rows and report identity. No capability is activated by this module.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from ai.capabilities import CAPABILITIES, DIMENSION_RULES, Surface, Source
from ai.conversation_contracts import FailureReason as R
from ai.multidimensional_request import SEX_WORDS, RACE_WORDS, AGE_PATTERN, RURAL_WORDS

# Only current assistant routes, not every data API in the registry. Filter
# functions are ordered after their input; catalog steps are not evidence.
_ROUTES = {
    ("county_profile", "IHME"): ("get_bmi_summary", "get_top_causes", "get_long_term_change"),
    ("county_cause_snapshot", "IHME"): ("get_county_cause_record",),
    ("county_cause_snapshot", "PLACES"): ("get_places_county_measure_trend", "filter_measurement_year_dataframe"),
    ("trend_comparison", "IHME"): ("get_cause_trend", "filter_dataframe"),
    ("trend_comparison", "PLACES_IHME"): ("get_places_ihme_county_trend_context", "filter_analysis_year_dataframe"),
    ("county_ranking", "IHME"): ("get_county_ranking",),
    ("demographic_disparity", "IHME"): ("get_county_disparity_ranking",),
    ("demographic_disparity", "PLACES_IHME"): ("get_places_ihme_demographic_disparity_context",),
    ("rurality_comparison", "PLACES_IHME"): ("get_places_ihme_rurality_comparison",),
}
# Parameter-to-canonical-value bindings. Exact parameter sets prevent injected
# filters, limit changes, or missing parameters. Resolver IDs are checked after
# resolution. Time filters bind the immediately preceding data result.
_PARAMS = {
    "get_bmi_summary": {"fips": "county", "year": "year"},
    "get_top_causes": {"fips": "county", "year": "year", "limit": "profile_limit"},
    "get_long_term_change": {"fips": "county"},
    "get_county_cause_record": {"fips": "county", "cause_id": "cause", "year": "year"},
    "get_places_county_measure_trend": {"fips": "county", "measure_id": "measure"},
    "filter_measurement_year_dataframe": {"measurement_year": "year"},
    "get_cause_trend": {"fips": "county", "cause_id": "cause"},
    "filter_dataframe": {"first_year": "first_year", "last_year": "last_year"},
    "get_places_ihme_county_trend_context": {"fips": "county", "places_measure_id": "measure", "ihme_cause_id": "cause"},
    "filter_analysis_year_dataframe": {"first_year": "first_year", "last_year": "last_year"},
    "get_county_ranking": {"cause_id": "cause", "year": "year"},
    "get_county_disparity_ranking": {"cause_id": "cause", "year": "year", "dimension": "dimension", "group_a_id": "group_a", "group_b_id": "group_b"},
    "get_places_ihme_demographic_disparity_context": {"ihme_cause_id": "cause", "ihme_year": "year", "places_measure_id": "measure", "places_measurement_year": "year", "dimension": "dimension", "group_a_id": "group_a", "group_b_id": "group_b"},
    "get_places_ihme_rurality_comparison": {"ihme_cause_id": "cause", "ihme_year": "year", "places_measure_id": "measure", "places_measurement_year": "year"},
}
_FILTER_OPERATIONS = {"filter_dataframe": "restrict_year_range",
                      "filter_analysis_year_dataframe": "restrict_analysis_year_range",
                      "filter_measurement_year_dataframe": "restrict_measurement_year"}
_CATALOG = {"resolve_county": "get_counties", "resolve_counties": "get_counties",
            "resolve_cause": None, "resolve_groups": "get_disparity_groups"}
_ID_CONTEXT = {"county": "fips", "cause": "cause_id", "measure": "places_measure_id",
               "group_a": "group_a_id", "group_b": "group_b_id"}
NATIONAL_GEOGRAPHIC_SCOPE = "United States"
# Closed vocabulary: exact whole-scope aliases only; no substring matching.
_NATIONAL = frozenset({
    "united states", "the united states", "united states of america",
    "the united states of america", "us", "usa", "u s", "u s a",
    "national", "nationally", "nation", "the nation", "nationwide",
    "national county universe", "national counties", "nationwide counties",
    "all counties", "all us counties", "all u s counties",
    "united states counties", "us counties", "u s counties",
    "all united states counties", "across us counties", "across u s counties",
    "across all us counties", "across all u s counties", "across all counties",
    "across the united states", "across united states", "across the nation",
})
# These explicit narrower universes must not be replaced by the national one,
# even if the parser emits a national alias or omits scope.
_NARROW_NATIONAL_SCOPE = re.compile(
    r"\b(?:lower\s+48|(?:contiguous|continental)\s+(?:United States|U\.?S\.?)"
    r"|(?:excluding|except|without)\s+(?:the\s+)?(?:U\.?S\.?\s+)?(?:territories|states|counties)"
    r"|(?:only|restricted to)\s+(?:the\s+)?(?:48|50)\s+states)\b", re.I)
_BROADER_COUNTY_SCOPE = re.compile(
    r"\b(?:nationwide|nationally|across (?:the )?(?:United States|nation)"
    r"|across (?:all |U\.?S\.? )?counties|(?:in|throughout) the nation"
    r"|throughout (?:the )?United States)\b", re.I)
_STATES = ("Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Jersey|New Mexico|New York|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West Virginia|Wisconsin|Wyoming|Puerto Rico|District of Columbia")
_STATE = re.compile(r"\b(?:" + _STATES + r")\b", re.I)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
# Deliberately asymmetric: these cues only stop execution; they never create
# a new executable interpretation or infer a demographic identifier.
_POP = re.compile(SEX_WORDS + "|" + RACE_WORDS + "|" + AGE_PATTERN +
                  r"|\b(?:children|adolescents|elderly|seniors|pregnant|indigenous|native americans?|age[ds]?\s+\d+|over\s+\d{1,3}\s+years|under\s+\d{1,3})\b", re.I)
_DEMOGRAPHIC_CUES = {
    "Sex": re.compile(SEX_WORDS, re.I),
    "Race / ethnicity": re.compile(RACE_WORDS, re.I),
    "Age group": re.compile(AGE_PATTERN, re.I),
}


class ConstraintViolation(ValueError):
    def __init__(self, reason: R, detail: str):
        super().__init__(detail)
        self.reason = reason


def _stop(reason, detail):
    raise ConstraintViolation(reason, detail)


def _norm(value):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).split())


def normalize_geographic_scope(scope):
    """Map exact national aliases only; preserve absence and restrictions."""
    if scope is not None and _norm(scope) in _NATIONAL:
        return NATIONAL_GEOGRAPHIC_SCOPE
    return scope


@dataclass(frozen=True)
class Constraint:
    name: str
    requested: object
    canonical: object
    origin: str
    binding: tuple[str, ...]
    # Packet 1 proves planned/resolved binding only, not evidence observation.
    observed: object = None


@dataclass(frozen=True)
class ConstraintContract:
    intent: str
    source: str
    route: tuple[str, ...]
    constraints: tuple[Constraint, ...]
    resolved_ids: tuple[tuple[str, object], ...] = ()
    changes: tuple[str, ...] = ()
    original_question: str | None = None
    resolved_labels: tuple[tuple[str, object], ...] = ()

    def value(self, name):
        return next((c.canonical for c in self.constraints if c.name == name), None)


def _route(intent, source):
    route = _ROUTES.get((intent, source))
    if route is None:
        _stop(R.OPERATION_UNSUPPORTED, "No validated assistant route consumes this operation and source.")
    for fn in route:
        if fn in _FILTER_OPERATIONS:
            continue
        cap = CAPABILITIES[fn]
        if not cap.executable or Surface.ASSISTANT not in cap.surfaces:
            _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The selected capability is not executable.")
    expected_sources = {"IHME": {Source.IHME}, "PLACES": {Source.PLACES},
                        "PLACES_IHME": {Source.IHME, Source.PLACES}}[source]
    actual_sources = {s for fn in route if fn in CAPABILITIES for s in CAPABILITIES[fn].sources}
    if actual_sources - {Source.RUCC} != expected_sources:
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The capability sources do not match the request.")
    return route


def bare_profile_place_mention(raw):
    """Preserve a literal place-like mention without resolving city vs county."""
    match = re.fullmatch(r"\s*(?i:what about)\s+([A-Z][A-Za-z'’-]*(?:\s+[A-Z][A-Za-z'’-]*){0,3})\s*[?]?\s*", raw)
    if not match:
        return None
    mention = match.group(1)
    if re.search(r"\b(?:County|Parish|Borough|Census Area)\b", mention):
        return None
    return mention


# A direction describes emphasis in the certified evidence, never a new filter.
# One vocabulary drives the provider schema, policy, and plan binding. Retain
# legacy directional synonyms and admit only exact neutral operation aliases.
_DIRECTION_GROUPS = {
    "county_ranking": {
        "rank": ("ranking", "rank counties", "ranked"),
        "highest": ("high", "top", "worst"),
        "lowest": ("low", "bottom", "best"),
        "ascending": (),
        "descending": (),
    },
    "trend_comparison": {
        "change": ("changed", "trend", "over time", "change over time",
                   "changed over time", "trend over time", "temporal change"),
        "increase": ("increasing", "up"),
        "decrease": ("decreasing", "down"),
        "improve": ("improvement",),
        "worsen": ("worsening",),
    },
    "demographic_disparity": {
        "higher": ("more affected", "higher burden", "greater", "greater than", "higher than"),
        "lower": ("less affected", "lower burden", "less than", "lower than"),
        "difference": (),
        "compare": ("comparison",),
    },
    "rurality_comparison": {
        "compare": ("comparison",),
    },
}

# An explicit unsupported selection is distinct from absence. The provider
# must not encode unsupported requests as null merely to satisfy its schema.
UNSUPPORTED_DIRECTION = "unsupported"
DIRECTION_SCHEMA_VALUES = (
    None, UNSUPPORTED_DIRECTION,
    *sorted({label for groups in _DIRECTION_GROUPS.values() for label in groups}),
)


def direction_schema_instructions():
    return "\n".join(
        f"- {intent}: " + ", ".join(groups)
        for intent, groups in _DIRECTION_GROUPS.items()
    )


def normalize_direction(intent, direction):
    """Canonicalize only exact, intent-specific synonyms; preserve unknowns."""
    if direction is None:
        return None
    groups = _DIRECTION_GROUPS.get(getattr(intent, "value", intent), {})
    for canonical, aliases in groups.items():
        if _norm(direction) in (canonical, *aliases):
            return canonical
    # Never turn an unknown or unsupported direction into an absent one.
    return direction


def check_constraints(intent, source, raw, county, cause, dimension, groups,
                      scope, years, direction=None, requested_attribution=None, requested_temporal_role=None):
    """Validate material constraint compatibility before defaults/resolution."""
    from ai.attribution_contract import validate_requested_basis
    validate_requested_basis(raw, requested_attribution)
    from ai.temporal_contract import validate_requested_time
    validate_requested_time(raw, requested_temporal_role, source)
    route = _route(intent, source)
    bindings = {v for fn in route for v in _PARAMS[fn].values()}
    disparity = "group_a" in bindings
    rurality = intent == "rurality_comparison"
    if not disparity and (dimension or groups or _POP.search(raw)):
        _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED,
              "This operation cannot apply the requested population restriction. No all-population substitute was executed.")
    if disparity:
        if len(groups) != 2 or dimension not in {d.name for d in DIMENSION_RULES} or _norm(groups[0]) == _norm(groups[1]):
            _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "Exactly two distinct groups in one validated comparison dimension are required.")
        cap = CAPABILITIES[route[0]] if route[0] in CAPABILITIES else None
        if not cap or dimension not in cap.comparison_dimensions:
            _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "The comparison dimension is not supported by this capability.")
        if any(pattern.search(raw) for name, pattern in _DEMOGRAPHIC_CUES.items() if name != dimension) or (dimension != "Age group" and re.search(r"\b(?:age[ds]?\s+\d+|\d{1,3}\s*\+|(?:under|over)\s+\d{1,3})\b", raw, re.I)):
            _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "A possible additional population constraint is not represented by the comparison.")
    if _POP.search(raw) and disparity and re.search(r"\b(?:children|adolescents|elderly|seniors|pregnant|under\s+\d{1,3}|over\s+\d{1,3})\b", raw, re.I):
        _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "A possible population restriction is not represented by the comparison.")
    if (scope is not None and normalize_geographic_scope(scope) != NATIONAL_GEOGRAPHIC_SCOPE) or (county and "county" not in bindings):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "The selected operation cannot apply this geographic restriction.")
    if scope is not None and "county" in bindings:
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "The selected operation cannot combine county and broader geographic scopes.")
    if _NARROW_NATIONAL_SCOPE.search(raw):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "A restricted national universe is not supported by this operation.")
    geographic_text = raw
    # Alaska within the actual race label is not a state qualifier. Mask only
    # that exact label when the comparison carries it; a second Alaska mention
    # or an explicit structured geographic scope still fails closed.
    if disparity and dimension == "Race / ethnicity" and any(
            re.search(r"\bAlaska\s+Native(?:s)?\b", str(group), re.I) for group in groups):
        geographic_text = re.sub(
            r"\bAlaska\s+Native(?:s)?\b(?!\s+(?:count(?:y|ies)|regions?|areas?|villages?|communities|community|lands?|territor(?:y|ies))\b)",
            "racial group", raw, flags=re.I)
    if "county" not in bindings and (_STATE.search(geographic_text) or re.search(r"\b(?:northeastern|northwestern|southeastern|southwestern|midwestern|southern|northern|western|eastern|coastal)\s+(?:U\.?S\.?\s+)?counties\b", raw, re.I) or re.search(r"\b(?:in|within|for|of)\s+[A-Za-z][A-Za-z .-]{1,45}\s+County\b", raw, re.I)):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "A possible subnational geography is not supported by the national operation.")
    if "county" in bindings and _BROADER_COUNTY_SCOPE.search(raw):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "A possible broader geographic scope cannot be represented by the county operation.")
    if not rurality and re.search(RURAL_WORDS, raw, re.I):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "This operation cannot apply a rurality restriction.")
    if rurality and re.search(r"\b(?:only|exclude|excluding|within|among)\b.{0,30}" + RURAL_WORDS, raw, re.I):
        _stop(R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED, "A possible rurality filter is not represented by the registered summary.")
    if cause and not ({"cause", "measure"} & bindings):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "This profile cannot restrict its evidence to the requested condition.")
    raw_years = {int(v) for v in _YEAR.findall(raw)}
    if rurality:
        # Classification year is not a health observation year.
        if re.search(r"\b(?:RUCC\s*2023|2023\s+RUCC)\b", raw, re.I):
            raw_years.discard(2023)
    years = set(years)
    if not raw_years <= years:
        _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "A year in the question is absent from the structured request.")
    if "first_year" in bindings:
        if len(years) > 2:
            _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "A trend accepts a single interval, not an arbitrary set of years.")
    elif len(years) > 1:
        _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "This operation accepts one observation year.")
    if disparity:
        # A lexical cue may veto a mismatched parsed group; it never assigns IDs.
        if dimension == "Sex":
            aliases = {"woman": "female", "women": "female", "female": "female", "females": "female",
                       "man": "male", "men": "male", "male": "male", "males": "male"}
            raw_groups = {aliases[v.casefold()] for v in re.findall(SEX_WORDS, raw, re.I)}
            parsed_groups = {aliases.get(_norm(v), _norm(v)) for v in groups}
            if not raw_groups <= parsed_groups:
                _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "A named sex is absent from the comparison groups.")
        if dimension == "Race / ethnicity":
            families = {"black": r"\b(?:black|african americans?)\b", "white": r"\bwhite\b",
                        "latino": r"\b(?:hispanics?|latinos?)\b", "asian": r"\basian\b",
                        "native": r"\b(?:american indian|alaska native|native american)\b"}
            def family(value):
                cleaned = re.sub(r"\bnon[- ]latino\b", "", str(value), flags=re.I)
                return {key for key, pattern in families.items() if re.search(pattern, cleaned, re.I)}
            if not family(raw) <= set().union(*(family(g) for g in groups)):
                _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "A named race/ethnicity is absent from the comparison groups.")
        if dimension == "Age group":
            raw_groups = {tuple(map(int, pair)) for pair in re.findall(AGE_PATTERN, raw, re.I)}
            parsed_groups = {tuple(map(int, pair)) for g in groups for pair in re.findall(AGE_PATTERN, str(g), re.I)}
            if not raw_groups <= parsed_groups:
                _stop(R.POPULATION_CONSTRAINT_UNSUPPORTED, "A named age band is absent from the comparison groups.")
    if (dimension == "Age group" and re.search(r"\bage[- ]standardized\b", raw, re.I)) or re.search(r"\bcrude\s+(?:rate|prevalence|burden)\b", raw, re.I):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The requested standardization basis is not supported by the route.")
    # Ranking evidence includes both endpoints; trend/disparity evidence
    # describes both directions. Specific selection/count is not implemented.
    if direction is not None:
        canonical_direction = normalize_direction(intent, direction)
        if not isinstance(canonical_direction, str) or canonical_direction not in _DIRECTION_GROUPS.get(intent, {}):
            _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The requested direction or selection is not represented by the analysis.")
    if intent in {"county_ranking", "demographic_disparity"} and re.search(r"\b(?:top|bottom|first|last)\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twenty)\b", raw, re.I):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "A requested ranking subset is not supported.")
    if re.search(r"\b(?:DALYs?|QALYs?|incidence|case fatality|PAF|population attributable fraction|death rate|mortality rate)\b", raw, re.I):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The requested outcome measure is not supported by this route.")
    if source == "IHME" and re.search(r"\b(?:prevalence|prevalent cases)\b", raw, re.I) and intent != "county_profile":
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "IHME YLL burden cannot substitute for requested prevalence.")
    if source == "PLACES" and re.search(r"\b(?:YLLs?|years of life lost)\b", raw, re.I):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "PLACES prevalence cannot substitute for requested YLL burden.")
    if ((re.search(r"\bCDC\s+PLACES\b", raw, re.I) and source == "IHME")
            or (re.search(r"\bIHME\b", raw, re.I) and source == "PLACES")):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "An explicitly named evidence source is absent from the route.")
    return route


def check_semantic(request):
    intent = request.intent.value
    years = [y for y in (request.year, request.start_year, request.end_year) if y is not None]
    # A snapshot must not reinterpret an interval, even a degenerate one;
    # a trend must not independently carry a snapshot year.
    if intent == "trend_comparison" and request.year is not None:
        _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "A trend requires a start/end interval, not a snapshot year.")
    if intent != "trend_comparison" and (request.start_year is not None or request.end_year is not None):
        _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "A snapshot or comparison cannot discard an explicit interval.")
    return check_constraints(intent, request.evidence_domain or "IHME", request.question.raw_text,
                             request.county_name, request.cause_name, request.demographic_dimension,
                             request.demographic_groups, request.geographic_scope, years, request.direction,
                             request.requested_attribution, request.requested_temporal_role)


def contract_for(classified, *, original=None):
    e = classified.extracted_entities
    intent, source = classified.intent.value, e.get("evidence_domain") or "IHME"
    years = tuple(sorted(set(e.get("years", []))))
    dimension, groups = e.get("dimension"), tuple(e.get("demographic_groups", []))
    county, cause, scope, direction = (e.get(k) for k in
        ("semantic_county_name", "semantic_cause_name", "geographic_scope", "direction"))
    route = check_constraints(intent, source, classified.question.raw_text, county, cause,
                              dimension, groups, scope, years, direction, e.get("requested_attribution"),
                              e.get("requested_temporal_role"))
    from ai.attribution_contract import route_basis
    values = {"source": source, "operation": intent,
              "measure_basis": route_basis(intent, source),
              "county": county, "cause": cause, "measure": cause,
              "dimension": dimension, "group_a": groups[0] if groups else None,
              "group_b": groups[1] if len(groups) > 1 else None,
              "geography": normalize_geographic_scope(scope) if scope is not None else ("county" if "county" in _PARAMS[route[0]].values() else NATIONAL_GEOGRAPHIC_SCOPE),
              "direction": normalize_direction(intent, direction), "profile_limit": 10}
    if intent == "trend_comparison":
        values.update(first_year=years[0] if years else 2000,
                      last_year=years[-1] if len(years) > 1 else 2019)
        if values["first_year"] >= values["last_year"]:
            _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "Trend endpoints are not an ordered interval.")
    else:
        values["year"] = years[0] if years else 2019
    result = []
    original_fields = {"source": "evidence_domain", "county": "county_name", "cause": "cause_name",
                       "measure": "cause_name", "year": "year", "first_year": "start_year",
                       "last_year": "end_year", "dimension": "demographic_dimension", "geography": "geographic_scope",
                       "direction": "direction", "measure_basis": "requested_attribution"}
    for name, value in values.items():
        bindings = tuple(f"{fn}.{param}" for fn in route for param, target in _PARAMS[fn].items() if target == name)
        if name in {"source", "operation", "geography", "measure_basis"}:
            bindings = route
        if name == "direction" and value:
            bindings = ("descriptive evidence includes both directions",)
        if not bindings:
            continue
        requested = getattr(original, original_fields[name], None) if original is not None and name in original_fields else value
        if name == "measure_basis":
            requested = e.get("requested_attribution")
        result.append(Constraint(name, requested, value, "fixed" if name == "measure_basis" else "default" if requested is None else "request", bindings))
    from ai.temporal_contract import ROUTE_TEMPORAL_ROLES
    result.append(Constraint("temporal_role", e.get("requested_temporal_role"),
                             ROUTE_TEMPORAL_ROLES[source], "fixed", route))
    # Record fixed filters from the authoritative registry, not invented group IDs.
    for fn in route:
        if fn not in CAPABILITIES:
            continue
        cap = CAPABILITIES[fn]
        fixed = cap.fixed_filters
        if dimension and cap.comparison_dimensions and dimension in cap.comparison_dimensions:
            fixed = next(d.fixed_filters for d in DIMENSION_RULES if d.name == dimension)
        if fixed:
            result.append(Constraint("fixed_population:" + fn, None, fixed, "fixed", (fn,)))
    if intent == "county_profile":
        result.append(Constraint("profile_historical_context", None, (2000, 2019),
                                 "fixed", ("get_long_term_change",)))
    return ConstraintContract(intent, source, route, tuple(result), changes=tuple(getattr(original, "constraint_changes", ())),
                              original_question=getattr(original, "original_question", None))


def bind_catalog_resolution(plan, contract):
    """Capture canonical resolver IDs once; do not trust later context edits."""
    names = {name for fn in contract.route for name in _PARAMS[fn].values() if name in _ID_CONTEXT}
    resolved_ids = tuple(sorted((name, plan.resolved_context.get(_ID_CONTEXT[name])) for name in names))
    if any(value is None for _, value in resolved_ids):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "A required catalog binding is unresolved.")
    label_keys = {"county": "location_name", "cause": "cause_name", "measure": "places_measure_name",
                  "group_a": "group_a_name", "group_b": "group_b_name"}
    labels = tuple(sorted((label_keys[name], plan.resolved_context.get(label_keys[name])) for name in names))
    bound = replace(contract, resolved_ids=resolved_ids, resolved_labels=labels)
    assert_plan_bindings(plan, bound, resolved=True)
    return bound


def assert_plan_bindings(plan, contract, *, resolved=False):
    """Require the ordered certified route and actual parameter bindings."""
    if plan.intent.value != contract.intent or (plan.resolved_context.get("evidence_domain") or "IHME") != contract.source:
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "Plan intent or evidence source differs from the contract.")
    from ai.attribution_contract import route_basis, validate_requested_basis
    validate_requested_basis(plan.question.raw_text, next((c.requested for c in contract.constraints if c.name == "measure_basis"), None))
    from ai.temporal_contract import ROUTE_TEMPORAL_ROLES, validate_requested_time
    validate_requested_time(plan.question.raw_text, next((c.requested for c in contract.constraints if c.name == "temporal_role"), None), contract.source)
    if contract.value("temporal_role") != ROUTE_TEMPORAL_ROLES[contract.source]:
        _stop(R.TEMPORAL_CONSTRAINT_UNSUPPORTED, "The plan time role differs from the registered route.")
    expected_basis = route_basis(contract.intent, contract.source)
    if contract.value("measure_basis") != expected_basis or plan.resolved_context.get("measure_basis") != expected_basis:
        _stop(R.MEASURE_CONSTRAINT_UNSUPPORTED, "The plan measure basis differs from the certified route.")
    if resolved and any(plan.resolved_context.get(key) != value for key, value in contract.resolved_labels):
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "Catalog labels changed after resolution.")
    executable = []
    for step in plan.steps:
        if step.operation in _CATALOG:
            expected = _CATALOG[step.operation]
            if (expected and step.function_name != expected) or (expected is None and step.function_name not in {"get_causes", "get_disparity_causes"}):
                _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "Unexpected catalog step.")
            continue
        executable.append(step)
    if tuple(s.function_name for s in executable) != contract.route:
        _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The plan does not contain the exact ordered capability route.")
    for step in executable:
        fn = step.function_name
        operation = _FILTER_OPERATIONS.get(fn) or CAPABILITIES[fn].operation
        if step.operation != operation or set(step.parameters) != set(_PARAMS[fn]):
            _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "The plan operation or parameter set differs from the certified binding.")
        for param, name in _PARAMS[fn].items():
            actual = step.parameters[param]
            if name in _ID_CONTEXT:
                if not resolved:
                    continue
                expected = dict(contract.resolved_ids).get(name)
                if expected is None or actual is None or plan.resolved_context.get(_ID_CONTEXT[name]) != expected:
                    _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, "A required catalog binding is unresolved.")
            else:
                expected = contract.value(name)
            if actual != expected:
                _stop(R.UNCONSUMED_REQUEST_CONSTRAINT, f"Plan parameter {param} does not match its constraint binding.")
