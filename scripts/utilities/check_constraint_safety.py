"""Packet 1 offline safety regressions. No API key or real warehouse required."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai.models import (AnalysisIntent as I, ResearchQuestion, SemanticAnalysisRequest,
                       ClassifiedQuestion, RequestPolicyDecision as D)
from ai.conversation_contracts import FailureReason as R
from ai.request_policy import apply_request_policy
from ai.semantic_adapter import semantic_request_to_classified
from ai.planner import build_analysis_plan
from ai.constraint_contract import assert_plan_bindings, bind_catalog_resolution, ConstraintViolation
from ai.capabilities import CAPABILITIES, CapabilityState


def request(text, intent=I.COUNTY_CAUSE_SNAPSHOT, **kw):
    defaults = dict(cause_name="Stroke", county_name="Milwaukee County",
                    evidence_domain="IHME", year=2019)
    defaults.update(kw)
    return SemanticAnalysisRequest(ResearchQuestion(text), intent, 1.0, **defaults)


def plan_for(req):
    policy = apply_request_policy(req)
    assert policy.decision is D.EXECUTE, policy
    classified = semantic_request_to_classified(policy.request, original_request=req)
    plan = build_analysis_plan(classified)
    assert not plan.unresolved_items, plan.unresolved_items
    return classified, plan


class ConstraintSafety(unittest.TestCase):
    def test_incident_and_other_population_drops(self):
        for text, intent, county, cause, date in (
            ("Heart disease among women in Milwaukee County", I.COUNTY_CAUSE_SNAPSHOT, "Milwaukee County", "heart disease", {}),
            ("Heart disease among Black residents in Milwaukee County", I.COUNTY_CAUSE_SNAPSHOT, "Milwaukee County", "heart disease", {}),
            ("Health profile of women in Milwaukee County", I.COUNTY_PROFILE, "Milwaukee County", None, {}),
            ("Counties with highest stroke burden among women", I.COUNTY_RANKING, None, "Stroke", {}),
            ("How heart disease changed among women in Milwaukee County in 2000–2019", I.TREND_COMPARISON, "Milwaukee County", "heart disease", dict(year=None, start_year=2000, end_year=2019)),
        ):
            dimension, group = ("Race / ethnicity", "Black") if "Black" in text else ("Sex", "Women")
            for parsed in (True, False):
                with self.subTest(text=text, parsed=parsed):
                    req = request(text, intent, county_name=county, cause_name=cause,
                                  demographic_dimension=dimension if parsed else None,
                                  demographic_groups=[group] if parsed else [], **date)
                    outcome = apply_request_policy(req)
                    self.assertEqual(outcome.decision, D.REJECT)
                    self.assertEqual(outcome.failure_reason, R.POPULATION_CONSTRAINT_UNSUPPORTED)

    def test_state_dropped_by_parser_or_planner(self):
        for scope in ("Wisconsin", None):
            req = request("Which Wisconsin counties have highest stroke burden?",
                          I.COUNTY_RANKING, county_name=None, geographic_scope=scope)
            result = apply_request_policy(req)
            self.assertEqual(result.decision, D.REJECT)
            self.assertEqual(result.failure_reason, R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)

    def test_national_scope_contract_across_routes(self):
        cases = (
            request("What counties lead the nation in ischemic heart disease YLL rate in 2019?",
                    I.COUNTY_RANKING, county_name=None, cause_name="ischemic heart disease"),
            request("Compare men and women for stroke across U.S. counties",
                    I.DEMOGRAPHIC_DISPARITY, county_name=None,
                    demographic_dimension="Sex", demographic_groups=["Men", "Women"]),
            request("Compare CDC PLACES and IHME stroke disparity by sex for men and women",
                    I.DEMOGRAPHIC_DISPARITY, county_name=None, evidence_domain="PLACES_IHME",
                    demographic_dimension="Sex", demographic_groups=["Men", "Women"]),
            request("Compare CDC PLACES and IHME stroke across rural and metropolitan counties",
                    I.RURALITY_COMPARISON, county_name=None, evidence_domain="PLACES_IHME"),
        )
        aliases = ("United States", "national", "nation", "the nation", "U.S. counties",
                   "across U.S. counties", "the United States", "nationwide counties",
                   "across all U.S. counties", "across the nation", "nationally")
        for req in cases:
            for alias in aliases:
                with self.subTest(intent=req.intent, source=req.evidence_domain, scope=alias):
                    original = replace(req, geographic_scope=alias)
                    policy = apply_request_policy(original)
                    self.assertIs(policy.decision, D.EXECUTE)
                    self.assertEqual(policy.request.geographic_scope, "United States")
                    classified, plan = plan_for(original)
                    self.assertEqual(plan.constraint_contract.value("geography"), "United States")
                    geography = next(c for c in plan.constraint_contract.constraints if c.name == "geography")
                    self.assertEqual(geography.requested, alias)
                    assert_plan_bindings(plan, plan.constraint_contract)
                    # Direct planner invocation also canonicalizes a synonym.
                    classified.extracted_entities["geographic_scope"] = alias
                    self.assertTrue(build_analysis_plan(classified).steps)
            for invalid in ("Wisconsin", "United States excluding Alaska", "worldwide",
                            "Canada", "national except territories", "lower 48", ""):
                with self.subTest(intent=req.intent, scope=invalid):
                    outcome = apply_request_policy(replace(req, geographic_scope=invalid))
                    self.assertIs(outcome.decision, D.REJECT)
                    self.assertIs(outcome.failure_reason, R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)
            self.assertIs(apply_request_policy(replace(req, county_name="Milwaukee County",
                                                      geographic_scope="the nation")).failure_reason,
                          R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)

    def test_national_alias_does_not_erase_geographic_restriction(self):
        for restriction in ("in Wisconsin", "excluding Alaska", "in the lower 48",
                            "in the contiguous United States", "excluding territories"):
            for scope in (None, "nation", "United States"):
                req = request("Rank counties by stroke YLL rate " + restriction,
                              I.COUNTY_RANKING, county_name=None, geographic_scope=scope)
                self.assertIs(apply_request_policy(req).failure_reason,
                              R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)
        for intent, changes in ((I.COUNTY_PROFILE, {"cause_name": None}),
                                (I.COUNTY_CAUSE_SNAPSHOT, {}),
                                (I.TREND_COMPARISON, {"year": None})):
            req = request("Analyze Milwaukee County", intent, **changes)
            for alias in ("nation", "across U.S. counties", "United States"):
                self.assertIs(apply_request_policy(replace(req, geographic_scope=alias)).failure_reason,
                              R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)
            scope_dropped = replace(req, question=ResearchQuestion("Analyze Milwaukee County across the nation"))
            self.assertIs(apply_request_policy(scope_dropped).failure_reason,
                          R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)

    def test_geography_and_time_and_source_constraints(self):
        cases = [
            (request("Compare stroke between men and women in Milwaukee County", I.DEMOGRAPHIC_DISPARITY,
                     demographic_dimension="Sex", demographic_groups=["Men", "Women"]), R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED),
            (request("Stroke in 2018 and 2019"), R.TEMPORAL_CONSTRAINT_UNSUPPORTED),
            (request("Stroke in 2018 and 2019", start_year=2018), R.TEMPORAL_CONSTRAINT_UNSUPPORTED),
            (request("Trend in stroke in 2000, 2010 and 2019", I.TREND_COMPARISON,
                     year=None, start_year=2000, end_year=2019), R.TEMPORAL_CONSTRAINT_UNSUPPORTED),
            (request("Trend in stroke in 2019", I.TREND_COMPARISON), R.TEMPORAL_CONSTRAINT_UNSUPPORTED),
            (request("Stroke incidence in Milwaukee County"), R.UNCONSUMED_REQUEST_CONSTRAINT),
            (request("CDC PLACES stroke in Milwaukee County"), R.UNCONSUMED_REQUEST_CONSTRAINT),
            (request("Stroke prevalence in Milwaukee County"), R.UNCONSUMED_REQUEST_CONSTRAINT),
            (request("Top 5 counties for stroke", I.COUNTY_RANKING, county_name=None), R.UNCONSUMED_REQUEST_CONSTRAINT),
            (request("Profile of Milwaukee County focused on stroke", I.COUNTY_PROFILE), R.UNCONSUMED_REQUEST_CONSTRAINT),
            (request("Compare stroke among men, women, and both sexes", I.DEMOGRAPHIC_DISPARITY,
                     county_name=None, demographic_dimension="Sex", demographic_groups=["Men", "Women", "Both"]), R.POPULATION_CONSTRAINT_UNSUPPORTED),
            (request("Compare women and men for stroke", I.DEMOGRAPHIC_DISPARITY,
                     county_name=None, demographic_dimension="Sex", demographic_groups=["Women", "Both"]), R.POPULATION_CONSTRAINT_UNSUPPORTED),
        ]
        for req, reason in cases:
            with self.subTest(question=req.question.raw_text):
                result = apply_request_policy(req)
                self.assertEqual(result.decision, D.REJECT)
                self.assertEqual(result.failure_reason, reason)

    def test_race_label_is_not_a_state_scope(self):
        text = "Compare stroke between Non-Latino American Indian or Alaska Native and Non-Latino White residents"
        req = request(text, I.DEMOGRAPHIC_DISPARITY, county_name=None,
                      demographic_dimension="Race / ethnicity",
                      demographic_groups=["Non-Latino American Indian or Alaska Native", "Non-Latino White"])
        self.assertIs(apply_request_policy(req).decision, D.EXECUTE)
        for raw in (text + " in Alaska", text + " in Wisconsin",
                    text.replace("Alaska Native and", "Alaska Native counties and")):
            result = apply_request_policy(replace(req, question=ResearchQuestion(raw)))
            self.assertIs(result.failure_reason, R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)
        self.assertIs(apply_request_policy(replace(req, geographic_scope="Alaska")).failure_reason,
                      R.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)

    def test_descriptive_direction_only(self):
        req = request("Are Black people more affected by diabetes than White people?",
                      I.DEMOGRAPHIC_DISPARITY, county_name=None, cause_name="diabetes",
                      demographic_dimension="Race / ethnicity", demographic_groups=["Black", "White"])
        for direction in ("higher", "more_affected", "less affected", "higher burden"):
            self.assertIs(apply_request_policy(replace(req, direction=direction)).decision, D.EXECUTE)
        for direction in ("top 5", "statistical significance", "unknown"):
            self.assertIs(apply_request_policy(replace(req, direction=direction)).failure_reason,
                          R.UNCONSUMED_REQUEST_CONSTRAINT)

    def test_unified_direction_contract(self):
        cases = [
            (request("Rank counties by breast cancer YLL rate in 2019.", I.COUNTY_RANKING,
                     county_name=None, cause_name="breast cancer"),
             {"rank":"rank", "ranking":"rank", "rank counties":"rank", "highest":"highest",
              "top":"highest", "ascending":"ascending"}, "increase"),
            (request("How has ischemic heart disease changed over time in Albany County, Wyoming?",
                     I.TREND_COMPARISON, county_name="Albany County, Wyoming",
                     cause_name="ischemic heart disease", year=None),
             {"change":"change", "changed over time":"change", "trend":"change",
              "change_over_time":"change", "increasing":"increase"}, "rank"),
            (request("Compare men and women for stroke", I.DEMOGRAPHIC_DISPARITY, county_name=None,
                     demographic_dimension="Sex", demographic_groups=["Men","Women"]),
             {"comparison":"compare", "difference":"difference", "more_affected":"higher"}, "rank"),
            (request("Compare CDC PLACES and IHME stroke across rural and metropolitan counties",
                     I.RURALITY_COMPARISON, county_name=None, evidence_domain="PLACES_IHME"),
             {"compare":"compare", "comparison":"compare"}, "rank"),
        ]
        for req, variants, wrong_intent in cases:
            for value, canonical in variants.items():
                with self.subTest(intent=req.intent, direction=value):
                    _, plan = plan_for(replace(req, direction=value))
                    self.assertEqual(plan.constraint_contract.value("direction"), canonical)
                    assert_plan_bindings(plan, plan.constraint_contract)
            self.assertIs(apply_request_policy(replace(req,direction=None)).decision, D.EXECUTE)
            for invalid in ("unsupported", "top 5", "statistical significance",
                            "unknown", "", wrong_intent):
                with self.subTest(intent=req.intent, invalid=invalid):
                    result = apply_request_policy(replace(req,direction=invalid))
                    self.assertIs(result.decision, D.REJECT)
                    self.assertIs(result.failure_reason,R.UNCONSUMED_REQUEST_CONSTRAINT)
        ranking = cases[0][0]
        for label in ("rank", None, "unsupported"):
            restricted = replace(ranking, question=ResearchQuestion("Rank the top 5 counties by breast cancer YLL rate in 2019."),
                                 direction=label)
            self.assertIs(apply_request_policy(restricted).failure_reason,R.UNCONSUMED_REQUEST_CONSTRAINT)

    def test_bare_place_cannot_execute_on_model_guess(self):
        req = request("What about Milwaukee?", I.COUNTY_PROFILE, cause_name=None,
                      county_name="Milwaukee County", needs_clarification=False)
        self.assertIs(apply_request_policy(req).decision, D.CLARIFY)
        self.assertIs(apply_request_policy(replace(req, question=ResearchQuestion("What about Milwaukee County?"))).decision,
                      D.EXECUTE)

    def test_existing_places_rejection(self):
        result = apply_request_policy(request("CDC PLACES stroke among women", evidence_domain="PLACES",
                    demographic_dimension="Sex", demographic_groups=["Women"]))
        self.assertEqual(result.failure_reason, R.DEMOGRAPHIC_COMBINATION_UNSUPPORTED)

    def test_all_nine_routes_bind(self):
        cases = [
            request("Stroke in Milwaukee County", year=None),
            request("CDC PLACES stroke prevalence in Milwaukee County in 2019", evidence_domain="PLACES"),
            request("Profile of Milwaukee County", I.COUNTY_PROFILE, cause_name=None),
            request("How has stroke changed in Milwaukee County?", I.TREND_COMPARISON, year=None),
            request("Compare CDC PLACES and IHME stroke trends in Milwaukee County", I.TREND_COMPARISON,
                    year=None, start_year=2018, end_year=2019, evidence_domain="PLACES_IHME"),
            request("Which counties have highest stroke burden?", I.COUNTY_RANKING, county_name=None, direction="highest"),
            request("Compare men and women for stroke", I.DEMOGRAPHIC_DISPARITY, county_name=None,
                    demographic_dimension="Sex", demographic_groups=["Men","Women"]),
            request("Compare CDC PLACES and IHME stroke disparity by sex for men and women", I.DEMOGRAPHIC_DISPARITY,
                    county_name=None, demographic_dimension="Sex", demographic_groups=["Men","Women"], evidence_domain="PLACES_IHME"),
            request("Compare CDC PLACES and IHME stroke across rural and metropolitan counties", I.RURALITY_COMPARISON,
                    county_name=None, evidence_domain="PLACES_IHME"),
        ]
        for req in cases:
            with self.subTest(question=req.question.raw_text):
                _, plan = plan_for(req)
                assert_plan_bindings(plan, plan.constraint_contract)
                self.assertTrue(all(c.observed is None for c in plan.constraint_contract.constraints))

    def test_planner_bypass_and_tamper(self):
        bad = ClassifiedQuestion(ResearchQuestion("Stroke among women"), I.COUNTY_CAUSE_SNAPSHOT, 1,
              {"years":[2019], "dimension":"Sex", "demographic_groups":["Women"]})
        plan = build_analysis_plan(bad)
        self.assertFalse(plan.steps)
        self.assertEqual(plan.resolved_context["failure_reason"], R.POPULATION_CONSTRAINT_UNSUPPORTED)
        classified, plan = plan_for(request("Stroke in Milwaukee County"))
        classified.extracted_entities["years"] = [2018]
        self.assertFalse(build_analysis_plan(classified).steps)
        step = plan.steps[-1]
        step.parameters["year"] = 2018
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(plan, plan.constraint_contract)

    def test_resolved_bindings_and_route_tamper(self):
        _, plan = plan_for(request("Stroke in Milwaukee County"))
        step = plan.steps[-1]
        step.parameters.update(fips="55079", cause_id=494)
        plan.resolved_context.update(fips="55079", cause_id=494)
        plan.constraint_contract = bind_catalog_resolution(plan, plan.constraint_contract)
        assert_plan_bindings(plan, plan.constraint_contract, resolved=True)
        step.parameters["fips"] = "01001"
        plan.resolved_context["fips"] = "01001"
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(plan, plan.constraint_contract, resolved=True)
        step.parameters["fips"] = "55079"
        plan.resolved_context["fips"] = "55079"
        step.parameters["limit"] = 5
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(plan, plan.constraint_contract, resolved=True)
        _, trend = plan_for(request("Stroke trend", I.TREND_COMPARISON, year=None))
        trend.steps.pop()
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(trend, trend.constraint_contract)

    def test_actual_pipeline_rejects_before_resolution_or_execution(self):
        from ai.research_assistant import run_research_assistant
        from scripts.utilities.check_conversational_core import Parser
        req = request("Heart disease among women in Milwaukee County",
                      demographic_dimension="Sex", demographic_groups=["Women"])
        with patch("ai.research_assistant.persist_research_telemetry"), \
             patch("ai.research_assistant.resolve_plan") as resolver, \
             patch("ai.research_assistant.execute_plan") as executor:
            result = run_research_assistant(req.question.raw_text, semantic_parser=Parser(req),
                                            conversation_mode=True)
            self.assertEqual(result.status, "reject")
            self.assertEqual(result.failure_reason, R.POPULATION_CONSTRAINT_UNSUPPORTED)
            self.assertIsNone(result.evidence_bundle)
            resolver.assert_not_called()
            executor.assert_not_called()

    def test_actual_resolver_and_executor_binding(self):
        import pandas as pd
        from ai.resolver import resolve_plan
        from ai.executor import execute_plan
        req = request("Stroke in Milwaukee County in 2019")
        classified, plan = plan_for(req)
        with patch("ai.resolver.resolve_county", return_value={"fips":"55079", "location_name":"Milwaukee County"}), \
             patch("ai.resolver.resolve_cause", return_value={"cause_id":494, "cause_name":"Stroke"}):
            resolved = resolve_plan(classified, plan)
        self.assertFalse(resolved.unresolved_items, resolved.unresolved_items)
        self.assertEqual(dict(resolved.constraint_contract.resolved_ids), {"county":"55079", "cause":494})
        with patch.dict("ai.executor.APPROVED_FUNCTIONS"):
            from ai.executor import APPROVED_FUNCTIONS
            from unittest.mock import Mock
            fn = Mock(return_value=pd.DataFrame([{"fips":"55079", "year":2019, "cause_id":494, "yll_rate":12.0}]))
            APPROVED_FUNCTIONS["get_county_cause_record"] = fn
            execute_plan(resolved)
            fn.assert_called_once_with(fips="55079", cause_id=494, year=2019)
            fn.reset_mock()
            resolved.steps[-1].parameters["year"] = 2018
            with self.assertRaises(ConstraintViolation):
                execute_plan(resolved)
            fn.assert_not_called()

    def test_exact_cause_precedes_shorthand(self):
        import pandas as pd
        from ai.resolver import resolve_cause
        catalog = pd.DataFrame([{"cause_id":1, "cause_name":"Ischemic heart disease"},
                                {"cause_id":2, "cause_name":"Hypertensive heart disease"}])
        self.assertEqual(resolve_cause("Hypertensive heart disease", catalog=catalog)["cause_id"], 2)
        self.assertEqual(resolve_cause("heart disease", catalog=catalog)["cause_id"], 1)

    def test_no_activation(self):
        for key in ("sex_age", "sex_rurality", "age_rurality"):
            self.assertEqual(CAPABILITIES[key].state, CapabilityState.PLANNED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
