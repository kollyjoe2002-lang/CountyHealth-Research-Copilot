"""Offline regression: release dates must never become observation dates."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ai.constraint_contract import ConstraintViolation, assert_plan_bindings
from ai.conversation_contracts import FailureReason as R
from ai.models import AnalysisIntent as I, ResearchQuestion, RequestPolicyDecision as D
from ai.planner import build_analysis_plan
from ai.request_policy import apply_request_policy
from ai.semantic_adapter import semantic_request_to_classified
from ai.temporal_contract import TEMPORAL_ROLES
from scripts.utilities.check_constraint_safety import request, plan_for

PROMPT = "Show CDC PLACES diabetes prevalence in Milwaukee County, Wisconsin for the 2023 release."
OBSERVATION = "Show CDC PLACES diabetes prevalence in Milwaukee County, Wisconsin for BRFSS measurement year 2023."


def places(text=OBSERVATION, **changes):
    return request(text, **dict(dict(cause_name="diabetes", county_name="Milwaukee County, Wisconsin",
                                     evidence_domain="PLACES", year=2023), **changes))


class TemporalSafety(unittest.TestCase):
    def assert_release_refused(self, req):
        outcome = apply_request_policy(req)
        self.assertIs(outcome.decision, D.REJECT)
        self.assertIs(outcome.failure_reason, R.RELEASE_TIME_CONSTRAINT_UNSUPPORTED)
        with self.assertRaises(ConstraintViolation) as error:
            semantic_request_to_classified(req)
        self.assertIs(error.exception.reason, R.RELEASE_TIME_CONSTRAINT_UNSUPPORTED)

    def test_observed_production_failure_and_lexical_variants(self):
        for text in (
            PROMPT,
            "Show age-adjusted diagnosed diabetes prevalence in Milwaukee County, Wisconsin using the CDC PLACES 2023 data release only, not BRFSS measurement year 2023.",
            "CDC PLACES diabetes prevalence, release year 2023",
            "CDC PLACES diabetes prevalence, RELEASE_YEAR=2023",
            "Diabetes prevalence from PLACES release2023",
            "Diabetes prevalence from the 2023 edition",
            "Diabetes prevalence published in 2023",
            "Diabetes prevalence as of 2023",
            "Use the latest release",
            "Use the 2023 vintage",
            "Use PLACES version 2023",
            "Use 2023release",
            "Use release year 2025 with measurement year 2023",
            "Use ２０２３ release",
        ):
            for role in (None, "measurement_year", "release_year"):
                with self.subTest(text=text, role=role):
                    self.assert_release_refused(places(text, requested_temporal_role=role))

    def test_structured_role_and_original_request_survive_normalization(self):
        for role in ("release_year", "unsupported", "invented", ""):
            with self.subTest(role=role):
                req = places("CDC PLACES diabetes prevalence in 2023", requested_temporal_role=role)
                self.assert_release_refused(req)
                with self.assertRaises(ConstraintViolation):
                    semantic_request_to_classified(replace(req, requested_temporal_role=None), original_request=req)
        with self.assertRaises(ConstraintViolation):
            semantic_request_to_classified(places(), original_request=places(PROMPT))

    def test_lexical_guard_independent_of_source_and_missing_year(self):
        for source in (None, "IHME", "PLACES", "PLACES_IHME"):
            self.assert_release_refused(places(PROMPT, evidence_domain=source, year=None))
        self.assert_release_refused(places(PROMPT, needs_clarification=True))

    def test_direct_planner_and_bound_plan(self):
        classified, plan = plan_for(places())
        classified.question = ResearchQuestion(PROMPT)
        rejected = build_analysis_plan(classified)
        self.assertFalse(rejected.steps)
        self.assertIs(rejected.resolved_context["failure_reason"], R.RELEASE_TIME_CONSTRAINT_UNSUPPORTED)
        classified, plan = plan_for(places())
        classified.extracted_entities["requested_temporal_role"] = "release_year"
        self.assertFalse(build_analysis_plan(classified).steps)
        plan.question = ResearchQuestion(PROMPT)
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(plan, plan.constraint_contract)
        _, plan = plan_for(places())
        forged = replace(plan.constraint_contract, constraints=tuple(
            replace(c, requested="release_year") if c.name == "temporal_role" else c
            for c in plan.constraint_contract.constraints))
        with self.assertRaises(ConstraintViolation):
            assert_plan_bindings(plan, forged)

    def test_positive_measurement_and_plain_year_controls(self):
        for text, role in ((OBSERVATION, "measurement_year"), (OBSERVATION, None),
                           ("CDC PLACES diabetes prevalence in Milwaukee County, Wisconsin in 2023", None),
                           ("CDC PLACES diabetes prevalence for observation year 2023", "observation_year")):
            with self.subTest(text=text, role=role):
                _, plan = plan_for(places(text, requested_temporal_role=role))
                self.assertEqual(plan.constraint_contract.value("temporal_role"), "measurement_year")
                steps = [s for s in plan.steps if s.function_name == "filter_measurement_year_dataframe"]
                self.assertEqual(len(steps), 1)
                self.assertEqual(steps[0].parameters, {"measurement_year": 2023})
                assert_plan_bindings(plan, plan.constraint_contract)

    def test_ihme_and_mixed_controls(self):
        for req, expected in (
            (request("IHME stroke in Milwaukee County in 2019"), "observation_year"),
            (request("Show stroke trend in Milwaukee County from 2000 to 2019", I.TREND_COMPARISON,
                     year=None, start_year=2000, end_year=2019), "observation_year"),
            (request("Compare CDC PLACES and IHME stroke in Milwaukee County from 2018 to 2019",
                     I.TREND_COMPARISON, evidence_domain="PLACES_IHME", year=None,
                     start_year=2018, end_year=2019), "aligned_observation_and_measurement_year"),
        ):
            _, plan = plan_for(req)
            self.assertEqual(plan.constraint_contract.value("temporal_role"), expected)
        self.assertIs(apply_request_policy(request("BRFSS measurement year 2019")).failure_reason,
                      R.TEMPORAL_CONSTRAINT_UNSUPPORTED)

    def test_followup_retains_lexical_and_structured_release(self):
        from ai.conversation_state import TurnParser, snapshot, restore
        class Parser:
            def parse(self, question):
                return places(question.raw_text, requested_temporal_role="measurement_year", year=2023)
        prior = places()
        turn = TurnParser(Parser(), prior=prior)
        merged = turn.parse(ResearchQuestion("Use the 2023 release instead"))
        self.assert_release_refused(restore(turn.proposal) if turn.proposal else merged)
        prior = places("CDC PLACES diabetes prevalence in 2023", requested_temporal_role="release_year")
        self.assertEqual(restore(snapshot(prior)).requested_temporal_role, "release_year")
        merged = TurnParser(Parser(), prior=prior).parse(ResearchQuestion("2022"))
        self.assert_release_refused(merged)
        merged = TurnParser(Parser(), prior=prior).parse(ResearchQuestion("Use measurement year 2023"))
        self.assert_release_refused(merged)

    def test_planned_routes_reject_before_activation(self):
        from ai.multidimensional_request import MultidimensionalRequest, SemanticPopulation
        req = request("Compare stroke among women aged 40 to 44 and 60 to 64 in 2019",
                      I.DEMOGRAPHIC_DISPARITY, county_name=None,
                      multidimensional=MultidimensionalRequest(fixed_sex="Female", comparison_dimension="age",
                      group_a=SemanticPopulation(age="40-44"), group_b=SemanticPopulation(age="60-64")))
        self.assertIs(apply_request_policy(req).decision, D.PLANNED)
        self.assert_release_refused(replace(req, requested_temporal_role="release_year"))

    def test_model_schema_and_parser_preservation(self):
        from ai.openai_semantic_parser import OpenAISemanticParser
        parser = OpenAISemanticParser.__new__(OpenAISemanticParser)
        parser.model = "offline-fixture"
        parser.client = Mock()
        payload = dict(intent="county_cause_snapshot", confidence=.99, county_name="Milwaukee County, Wisconsin",
                       cause_name="diabetes", year=2023, start_year=None, end_year=None,
                       demographic_dimension=None, demographic_groups=[], direction=None,
                       geographic_scope=None, evidence_domain="PLACES", needs_clarification=False,
                       clarification_question=None, explanation="", multidimensional=None,
                       requested_attribution=None, requested_temporal_role="release_year")
        parser.client.responses.create.return_value = SimpleNamespace(output_text=json.dumps(payload), model="offline-fixture")
        parsed = parser.parse(ResearchQuestion(PROMPT))
        self.assertEqual(parsed.requested_temporal_role, "release_year")
        self.assert_release_refused(parsed)
        schema = parser.client.responses.create.call_args.kwargs["text"]["format"]["schema"]
        self.assertIn("requested_temporal_role", schema["required"])
        self.assertEqual(schema["properties"]["requested_temporal_role"]["enum"], list(TEMPORAL_ROLES))
        payload["requested_temporal_role"] = None
        parser.client.responses.create.return_value = SimpleNamespace(output_text=json.dumps(payload), model="offline-fixture")
        self.assert_release_refused(parser.parse(ResearchQuestion(PROMPT)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
