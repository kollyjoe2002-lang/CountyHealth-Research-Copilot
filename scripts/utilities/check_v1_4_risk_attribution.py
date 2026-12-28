"""Offline request/route attribution contract; no credentials or activation."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ai.attribution_contract import route_basis, basis_label, validate_requested_basis
from ai.constraint_contract import ConstraintViolation, assert_plan_bindings
from ai.conversation_contracts import FailureReason as R
from ai.models import AnalysisIntent as I, ResearchQuestion, RequestPolicyDecision as D
from ai.request_policy import apply_request_policy
from ai.planner import build_analysis_plan
from ai.semantic_adapter import semantic_request_to_classified
from scripts.utilities.check_constraint_safety import request, plan_for


class AttributionContract(unittest.TestCase):
    def test_explicit_risk_veto_even_if_parser_omits(self):
        for text in (
            "Total disease burden", "Total ischemic heart disease YLLs",
            "Total pancreatic cancer burden", "All-risk YLLs", "Overall YLLs",
            "YLL attributable to high BMI", "BMI-attributable stroke burden",
            "Smoking-attributable stroke burden", "YLL due to smoking",
            "Stroke YLL from obesity", "BMI-related burden",
            "Non-optimal BMI burden", "YLL regardless of BMI",
            "YLL excluding BMI", "BMI-independent YLLs",
            "Population attributable fraction", "PAF",
        ):
            with self.subTest(text=text):
                req = request(f"{text} in Milwaukee County in 2019")
                result = apply_request_policy(req)
                self.assertIs(result.decision, D.REJECT)
                self.assertIs(result.failure_reason, R.MEASURE_CONSTRAINT_UNSUPPORTED)
                with self.assertRaises(ConstraintViolation):
                    semantic_request_to_classified(req)
                classified, _ = plan_for(request("IHME stroke in Milwaukee County in 2019"))
                classified.question = req.question
                self.assertFalse(build_analysis_plan(classified).steps)

    def test_structured_constraints_cannot_disappear(self):
        for basis in ("non_optimal_bmi", "total", "other_risk", "unsupported", "invented", ""):
            req = request("IHME stroke in Milwaukee County", requested_attribution=basis)
            with self.subTest(basis=basis):
                self.assertIs(apply_request_policy(req).failure_reason, R.MEASURE_CONSTRAINT_UNSUPPORTED)
                with self.assertRaises(ConstraintViolation):
                    semantic_request_to_classified(replace(req, requested_attribution=None), original_request=req)

    def test_generic_scope_not_imputed_as_requested(self):
        for text in ("IHME stroke burden", "IHME stroke YLL rate", "IHME all causes",
                     "IHME stroke for total population"):
            with self.subTest(text=text):
                req = request(text)
                result = apply_request_policy(req)
                self.assertIs(result.decision, D.EXECUTE)
                self.assertIn("not total disease YLLs", " ".join(result.assumptions))
                _, plan = plan_for(req)
                c = next(c for c in plan.constraint_contract.constraints if c.name == "measure_basis")
                self.assertIsNone(c.requested)
                self.assertEqual(c.origin, "fixed")
                self.assertEqual(c.canonical, route_basis(req.intent.value, "IHME"))

    def test_all_route_families_and_mutation(self):
        for req in (
            request("IHME stroke"),
            request("CDC PLACES stroke prevalence", evidence_domain="PLACES"),
            request("County profile", I.COUNTY_PROFILE, cause_name=None),
            request("IHME stroke over time", I.TREND_COMPARISON, year=None, start_year=2000, end_year=2019),
            request("Compare CDC PLACES and IHME stroke over time", I.TREND_COMPARISON, year=None, start_year=2018, end_year=2019, evidence_domain="PLACES_IHME"),
            request("Rank counties by stroke", I.COUNTY_RANKING, county_name=None),
            request("Compare men and women for stroke", I.DEMOGRAPHIC_DISPARITY, county_name=None, demographic_dimension="Sex", demographic_groups=["Men", "Women"]),
            request("Compare CDC PLACES and IHME stroke for men and women", I.DEMOGRAPHIC_DISPARITY, county_name=None, evidence_domain="PLACES_IHME", demographic_dimension="Sex", demographic_groups=["Men", "Women"]),
            request("Compare CDC PLACES and IHME stroke across rural and metropolitan counties", I.RURALITY_COMPARISON, county_name=None, evidence_domain="PLACES_IHME"),
        ):
            with self.subTest(intent=req.intent, source=req.evidence_domain):
                classified, plan = plan_for(req)
                expected = route_basis(req.intent.value, req.evidence_domain)
                self.assertEqual(plan.resolved_context["measure_basis"], expected)
                self.assertEqual(plan.constraint_contract.value("measure_basis"), expected)
                self.assertIn(basis_label(expected), apply_request_policy(req).assumptions)
                plan.resolved_context["measure_basis"] = "total_yll"
                with self.assertRaises(ConstraintViolation):
                    assert_plan_bindings(plan, plan.constraint_contract)
                plan.resolved_context["measure_basis"] = expected
                forged = replace(plan.constraint_contract, constraints=tuple(
                    replace(c, canonical="total_yll") if c.name == "measure_basis" else c
                    for c in plan.constraint_contract.constraints))
                with self.assertRaises(ConstraintViolation):
                    assert_plan_bindings(plan, forged)
                classified.extracted_entities["requested_attribution"] = "total"
                self.assertFalse(build_analysis_plan(classified).steps)

    def test_followup_and_state_preserve_risk_constraint(self):
        from ai.conversation_state import TurnParser, snapshot, restore
        class Parser:
            def parse(self, question):
                # Simulate a model omitting an explicit lexical measure.
                return request(question.raw_text, requested_attribution=None, year=2018)
        prior = request("IHME stroke in Milwaukee County in 2019")
        turn = TurnParser(Parser(), prior=prior)
        turn.parse(ResearchQuestion("Use 2018 total disease burden"))
        self.assertTrue(turn.merge_conflict)
        proposed = restore(turn.proposal)
        self.assertIs(apply_request_policy(proposed).failure_reason, R.MEASURE_CONSTRAINT_UNSUPPORTED)
        risk = replace(prior, requested_attribution="total")
        self.assertEqual(restore(snapshot(risk)).requested_attribution, "total")
        committed = TurnParser(Parser(), prior=risk).parse(ResearchQuestion("2018"))
        self.assertEqual(committed.requested_attribution, "total")
        self.assertIs(apply_request_policy(committed).failure_reason, R.MEASURE_CONSTRAINT_UNSUPPORTED)

    def test_planned_and_combined_reject_measure_veto(self):
        for req in (
            request("Compare total stroke YLLs among women aged 60 to 64 and 80 to 84", I.DEMOGRAPHIC_DISPARITY, county_name=None),
            request("Compare CDC PLACES prevalence and smoking-attributable IHME stroke", I.TREND_COMPARISON, evidence_domain="PLACES_IHME", year=None, start_year=2018, end_year=2019),
            request("CDC PLACES stroke prevalence", evidence_domain="PLACES", requested_attribution="total"),
        ):
            self.assertIs(apply_request_policy(req).failure_reason, R.MEASURE_CONSTRAINT_UNSUPPORTED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
