"""Packet 3 offline safety checks. Synthetic evidence; no API or warehouse."""
from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from ai.models import AnalysisIntent, EvidenceBundle, EvidenceItem, ResearchQuestion
from ai.runtime_integrity import (RuntimeConfigurationError, validate_configuration,
    make_openai_client, record_event, diagnostic_scope, current_events)
from ai.scientific_provenance import (IHME_PROVENANCE, PLACES_HISTORY,
    validate_scientific_language)
from ai.evidence import build_evidence_claims
from ai.report_writer import write_research_report, report_to_markdown
from app.research_presentation import report_is_safe

KEY = "sk-fake-offline-test-only"


class SyntheticAuthenticationError(Exception):
    status_code = 401


class RuntimeChecks(unittest.TestCase):
    def test_duplicate_secret_rejected_even_when_identical(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            path = Path(directory) / "secrets.toml"
            for value in (KEY, "sk-stale-offline"):
                path.write_text(f'OPENAI_API_KEY = "{value}"\n')
                with self.assertRaises(RuntimeConfigurationError) as cm:
                    validate_configuration(secret_paths=[path])
                self.assertNotIn(value, str(cm.exception))

    def test_missing_and_unreadable_config(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = Path(directory) / "secrets.toml"
            self.assertIsNone(validate_configuration(secret_paths=[path]))
            with self.assertRaises(RuntimeConfigurationError):
                validate_configuration(require_key=True, secret_paths=[path])
            path.write_text("broken=[")
            with self.assertRaises(RuntimeConfigurationError):
                validate_configuration(secret_paths=[path])

    def test_client_uses_explicit_key_and_redacted_fingerprint(self):
        factory = Mock()
        with patch.dict(os.environ, {"OPENAI_API_KEY": KEY}), patch("ai.runtime_integrity._secret_paths", return_value=()), patch("ai.runtime_integrity._LAST_FINGERPRINT", None):
            with self.assertLogs("ai.runtime_integrity", level="INFO") as logs:
                client = make_openai_client(factory, stage="semantic_parser", model="gpt-5.6")
            factory.assert_called_once_with(api_key=KEY)
            self.assertIs(client, factory.return_value)
            self.assertNotIn(KEY, " ".join(logs.output))
            self.assertIn("source=environment fingerprint=", " ".join(logs.output))

    def test_all_three_clients_refuse_conflict(self):
        from ai import openai_semantic_parser, openai_interpretation_provider, entailment_judge
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
            path = Path(directory) / "secrets.toml"
            path.write_text('OPENAI_API_KEY = "sk-stale-offline"')
            for module, cls in ((openai_semantic_parser, openai_semantic_parser.OpenAISemanticParser),
                                (openai_interpretation_provider, openai_interpretation_provider.OpenAIInterpretationProvider),
                                (entailment_judge, entailment_judge.OpenAIEntailmentJudge)):
                with self.subTest(module=module.__name__), patch.object(module, "OpenAI") as factory, patch(
                    "ai.runtime_integrity._secret_paths", return_value=[path]):
                    with self.assertRaises(RuntimeConfigurationError):
                        cls()
                    factory.assert_not_called()

    def test_diagnostic_status_model_and_scope_no_raw_message(self):
        @diagnostic_scope
        def run():
            try:
                try:
                    raise SyntheticAuthenticationError("key=" + KEY)
                except SyntheticAuthenticationError as exc:
                    raise RuntimeError("wrapped " + KEY) from exc
            except RuntimeError as exc:
                with self.assertLogs("ai.runtime_integrity", level="WARNING") as logs:
                    record_event("semantic_parser", model="gpt-5.6", error=exc)
                self.assertNotIn(KEY, " ".join(logs.output))
            record_event("interpretation", model="gpt-5.6",
                         response=SimpleNamespace(model="gpt-5.6-2026-01-01"))
            return current_events()
        events = run()
        self.assertEqual(events[0]["http_status"], 401)
        self.assertEqual(events[0]["exception_class"], "SyntheticAuthenticationError")
        self.assertEqual(events[1]["reported_model"], "gpt-5.6-2026-01-01")
        self.assertNotIn(KEY, json.dumps(events))
        self.assertEqual(current_events(), ())

    def test_turn_telemetry_records_sanitized_failure(self):
        from ai.models import TelemetryContext
        from ai.research_assistant import run_research_assistant
        from ai.telemetry import build_research_telemetry_event

        class FailingParser:
            def parse(self, question):
                raise SyntheticAuthenticationError(KEY)

        with patch("ai.research_assistant.persist_research_telemetry"):
            outcome = run_research_assistant("Synthetic county question", semantic_parser=FailingParser(),
                                             conversation_mode=True)
        self.assertEqual(outcome.status, "infrastructure_error")
        event = build_research_telemetry_event(outcome, context=TelemetryContext())
        diagnostic = event.metadata["runtime_diagnostics"][-1]
        self.assertEqual(diagnostic["http_status"], 401)
        self.assertEqual(diagnostic["exception_class"], "SyntheticAuthenticationError")
        self.assertNotIn(KEY, json.dumps(event.metadata))
        self.assertNotIn("Synthetic county question", json.dumps(event.metadata))

    def test_actual_parser_failure_metadata_not_raw_exception(self):
        from ai.openai_semantic_parser import OpenAISemanticParser, SemanticParserError
        factory = Mock()
        factory.return_value.responses.create.side_effect = SyntheticAuthenticationError(KEY)
        @diagnostic_scope
        def attempt():
            with patch("ai.openai_semantic_parser.OpenAI", factory), patch(
                "ai.runtime_integrity._secret_paths", return_value=()), patch.dict(os.environ, {"OPENAI_API_KEY": KEY}):
                with self.assertRaises(SemanticParserError) as cm:
                    OpenAISemanticParser().parse(ResearchQuestion("Synthetic question"))
                self.assertNotIn(KEY, str(cm.exception))
            return current_events()
        events = attempt()
        self.assertEqual(events[-1]["http_status"], 401)
        self.assertEqual(events[-1]["configured_model"], "gpt-5.6")


class ScientificChecks(unittest.TestCase):
    def cross_source(self):
        data = pd.DataFrame({"analysis_year":[2018,2019,2020],
            "places_age_adjusted_prevalence":[8.0,10.0,9.0], "ihme_yll_rate":[100.0,120.0,None],
            "places_available":[True,True,True], "ihme_available":[True,True,False],
            "same_year_overlap":[True,True,False]})
        return EvidenceBundle(ResearchQuestion("Synthetic history"), AnalysisIntent.TREND_COMPARISON,
            [EvidenceItem("table","Synthetic observations",data,"get_places_ihme_county_trend_context",{})],
            [], {"evidence_domain":"PLACES_IHME"})

    def test_neutral_places_claim_all_observation_years(self):
        claims = {c.claim_id:c for c in build_evidence_claims(self.cross_source())}
        claim = claims["trend.places_prevalence_observations"]
        for value in ("8.00% in 2018","10.00% in 2019","9.00% in 2020"):
            self.assertIn(value,claim.text)
        self.assertNotIn("trend.places_prevalence_change",claims)
        self.assertEqual(claims["source.ihme_provenance"].units,"unknown")
        self.assertEqual(claims["source.places_history"].text,PLACES_HISTORY)
        validate_scientific_language(claim.text, places_history=True)

    def test_source_guard_preserves_ihme_and_blocks_places_inference(self):
        for unsafe in ("CDC PLACES prevalence increased by 2 percentage points.",
                       "Prevalence fell.", "It improved.", "A stable trend.",
                       "PLACES was higher in 2019.", "It doubled.",
                       "The IHME rate increased and PLACES prevalence rose.",
                       "IHME reported values attributable to high BMI.",
                       "The YLL rate is 10 per 100,000 residents."):
            with self.subTest(unsafe=unsafe), self.assertRaises(ValueError):
                validate_scientific_language(unsafe, places_history=True)
        for safe in (IHME_PROVENANCE, PLACES_HISTORY,
                     "CDC PLACES prevalence was 8% in 2018; 9% in 2020.",
                     "IHME YLL rate increased from 100 in 2018 to 120 in 2019."):
            validate_scientific_language(safe, places_history=True)

    def test_deterministic_report_not_withheld_for_missing_provenance(self):
        report = write_research_report(self.cross_source())
        self.assertIn(IHME_PROVENANCE,report.limitations)
        self.assertIn(PLACES_HISTORY,report.limitations)
        self.assertTrue(report_is_safe(report))
        self.assertIn("source-reported scale",report_to_markdown(report))

    def test_verified_cross_source_report_export_and_single_ihme_observation(self):
        from scripts.utilities.check_evidence_integrity import resolved, execute, CASES
        from ai.evidence_integrity import verify_receipt
        from ai.exporter import export_docx_bytes
        from ai.constraint_contract import ConstraintViolation
        from dataclasses import replace
        plan = resolved(CASES[4])
        bundle = execute(plan)
        verify_receipt(bundle, plan, required=True)
        report = write_research_report(bundle)
        self.assertIn("County observations by source and measurement year", report.title)
        self.assertIn("IHME YLL rate observation", " ".join(report.findings))
        self.assertNotIn("did not change", " ".join(report.findings))
        self.assertTrue(report_is_safe(report))
        self.assertIn(IHME_PROVENANCE, report_to_markdown(report))
        self.assertGreater(len(export_docx_bytes(report)), 1000)
        with self.assertRaises(ConstraintViolation):
            report_to_markdown(replace(report, findings=["PLACES prevalence rose."]))

    def test_source_claim_contract_and_mutations(self):
        from dataclasses import replace
        from scripts.utilities.check_ai_evidence_claims import validate_claim_provenance
        bundle = self.cross_source()
        claims = build_evidence_claims(bundle)
        validate_claim_provenance(bundle, claims)
        for i, claim in enumerate(claims):
            if claim.source_function != "source_provenance":
                continue
            for invalid in (replace(claim, metadata={}), replace(claim, text="Unverified claim"),
                            replace(claim, units="per 100,000")):
                with self.assertRaises(AssertionError):
                    validate_claim_provenance(bundle, claims[:i] + [invalid] + claims[i+1:])
            with self.assertRaises(AssertionError):
                validate_claim_provenance(bundle, claims[:i] + claims[i+1:])

    def test_parser_preserves_bare_place_and_normalizes_direction(self):
        from ai.openai_semantic_parser import OpenAISemanticParser
        from ai.request_policy import apply_request_policy
        parser = OpenAISemanticParser.__new__(OpenAISemanticParser)
        parser.model = "offline-fixture"
        parser.client = Mock()
        data = dict(intent="county_profile", confidence=0.95, county_name=None,
                    cause_name=None, year=None, start_year=None, end_year=None,
                    demographic_dimension=None, demographic_groups=[], direction=None,
                    geographic_scope=None, evidence_domain=None, needs_clarification=False,
                    clarification_question=None, explanation="", multidimensional=None)
        def parse(text, **changes):
            parser.client.responses.create.return_value = SimpleNamespace(
                output_text=json.dumps(dict(data, **changes)), model="offline-fixture")
            return parser.parse(ResearchQuestion(text))
        req = parse("What about Milwaukee?")
        self.assertEqual(req.county_name, "Milwaukee")
        self.assertTrue(req.needs_clarification)
        self.assertEqual(apply_request_policy(req).decision.value, "clarify")
        guessed = parse("What about Milwaukee?", county_name="Milwaukee County")
        self.assertEqual(guessed.county_name, "Milwaukee")
        from ai.research_assistant import run_research_assistant
        from ai.conversation_contracts import FailureReason
        with patch("ai.research_assistant.persist_research_telemetry"), patch(
                "ai.research_assistant.execute_plan") as executor:
            outcome = run_research_assistant("What about Milwaukee?", semantic_parser=parser,
                                             conversation_mode=True)
        self.assertEqual(outcome.status, "clarify")
        self.assertIs(outcome.failure_reason, FailureReason.AMBIGUOUS_COUNTY)
        executor.assert_not_called()
        req = parse("Are Black people more affected by diabetes than White people?",
                    intent="demographic_disparity", cause_name="diabetes",
                    demographic_dimension="Race / ethnicity", demographic_groups=["Black","White"],
                    direction="more_affected", year=2019, evidence_domain="IHME")
        self.assertEqual(req.direction, "higher")
        self.assertEqual(apply_request_policy(req).decision.value, "execute")

    def test_release_year_does_not_execute_or_produce_evidence(self):
        from ai.research_assistant import run_research_assistant
        from ai.conversation_contracts import FailureReason
        from scripts.utilities.check_v1_4_temporal_constraint_safety import PROMPT, places
        parser = Mock()
        parser.merge_conflict = False
        # Reproduce the deployed false mapping even when the model omits the role.
        parser.parse.return_value = places(PROMPT, requested_temporal_role=None)
        for conversation_mode in (False, True):
            with patch("ai.research_assistant.persist_research_telemetry"), patch(
                    "ai.research_assistant.build_analysis_plan") as planner, patch(
                    "ai.research_assistant.execute_plan") as executor:
                outcome = run_research_assistant(PROMPT, semantic_parser=parser,
                                                 conversation_mode=conversation_mode)
            self.assertEqual(outcome.status, "reject")
            self.assertIs(outcome.failure_reason, FailureReason.RELEASE_TIME_CONSTRAINT_UNSUPPORTED)
            self.assertIsNone(outcome.resolved_plan)
            self.assertIsNone(outcome.evidence_bundle)
            self.assertIn("No measurement-year substitute", outcome.conversation_response.text)
            planner.assert_not_called()
            executor.assert_not_called()

    def test_parser_direction_schema_and_rejection(self):
        from ai.constraint_contract import DIRECTION_SCHEMA_VALUES
        from ai.openai_semantic_parser import OpenAISemanticParser
        from ai.request_policy import apply_request_policy
        from ai.conversation_contracts import FailureReason
        parser = OpenAISemanticParser.__new__(OpenAISemanticParser)
        parser.model = "offline-fixture"
        parser.client = Mock()
        data = dict(intent="county_ranking", confidence=0.95, county_name=None,
                    cause_name="breast cancer", year=2019, start_year=None, end_year=None,
                    demographic_dimension=None, demographic_groups=[], direction=None,
                    geographic_scope=None, evidence_domain="IHME", needs_clarification=False,
                    clarification_question=None, explanation="", multidimensional=None)
        def parse(text, **changes):
            parser.client.responses.create.return_value = SimpleNamespace(
                output_text=json.dumps(dict(data, **changes)), model="offline-fixture")
            return parser.parse(ResearchQuestion(text))
        for label, expected in ((None, None), ("rank","rank"), ("ranking","rank")):
            req = parse("Rank counties by breast cancer YLL rate in 2019.", direction=label)
            self.assertEqual(req.direction, expected)
            self.assertEqual(apply_request_policy(req).decision.value, "execute")
        kwargs = parser.client.responses.create.call_args.kwargs
        schema = kwargs["text"]["format"]["schema"]["properties"]["direction"]
        self.assertEqual(schema["enum"], list(DIRECTION_SCHEMA_VALUES))
        self.assertTrue({None, "rank", "change", "higher", "lower", "compare", "unsupported"} <= set(schema["enum"]))
        self.assertNotIn("top 5", schema["enum"])
        self.assertIn("unsupported", kwargs["instructions"])
        for label, expected in ((None,None), ("change","change"), ("change over time","change")):
            req = parse("How has ischemic heart disease changed over time in Albany County, Wyoming?",
                        intent="trend_comparison", county_name="Albany County, Wyoming",
                        cause_name="ischemic heart disease", year=None, direction=label)
            self.assertEqual(req.direction, expected)
            self.assertEqual(apply_request_policy(req).decision.value, "execute")
        for label in ("unsupported","top 5","increase"):
            req = parse("Rank the top 5 counties by breast cancer YLL rate in 2019.", direction=label)
            self.assertIs(apply_request_policy(req).failure_reason, FailureReason.UNCONSUMED_REQUEST_CONSTRAINT)
            self.assertEqual(req.direction, label)

    def test_parser_geographic_scope_and_matrix_diagnostic(self):
        from ai.openai_semantic_parser import OpenAISemanticParser
        from ai.request_policy import apply_request_policy
        from ai.conversation_contracts import FailureReason
        from scripts.utilities import check_v1_question_matrix as matrix
        parser = OpenAISemanticParser.__new__(OpenAISemanticParser)
        parser.model = "offline-fixture"
        parser.client = Mock()
        question = "What counties lead the nation in ischemic heart disease YLL rate in 2019?"
        data = dict(intent="county_ranking", confidence=0.96, county_name=None,
                    cause_name="ischemic heart disease", year=2019, start_year=None, end_year=None,
                    demographic_dimension=None, demographic_groups=[], direction="highest",
                    geographic_scope=None, evidence_domain="IHME", needs_clarification=False,
                    clarification_question=None, explanation="not logged", multidimensional=None)
        def parse(scope):
            parser.client.responses.create.return_value = SimpleNamespace(
                output_text=json.dumps(dict(data, geographic_scope=scope)), model="offline-fixture")
            return parser.parse(ResearchQuestion(question))
        for alias in ("nation", "the nation", "across U.S. counties", "nationwide counties"):
            req = parse(alias)
            self.assertEqual(req.geographic_scope, "United States")
            self.assertEqual(apply_request_policy(req).decision.value, "execute")
        for scope in ("Wisconsin", "United States excluding Alaska", "Canada"):
            req = parse(scope)
            self.assertEqual(req.geographic_scope, scope)
            self.assertIs(apply_request_policy(req).failure_reason,
                          FailureReason.GEOGRAPHIC_CONSTRAINT_UNSUPPORTED)
        instructions = parser.client.responses.create.call_args.kwargs["instructions"]
        self.assertIn('exactly "United States"', instructions)
        self.assertIn("Preserve explicit states", instructions)
        case = matrix.QuestionCase("fixture", "county_ranking", question, "county_ranking")
        # Use the original semantic response, including rejected literal scope,
        # rather than calling the model again to diagnose a different response.
        with patch.object(matrix, "OpenAISemanticParser") as factory, \
             patch.object(matrix, "run_research_assistant") as answer:
            factory.return_value.parse.return_value = req
            def fail(text, *, semantic_parser):
                self.assertIs(semantic_parser.parse(ResearchQuestion(text)), req)
                raise ValueError("synthetic rejection")
            answer.side_effect = fail
            passed, message = matrix.run_case(case)
            self.assertFalse(passed)
            factory.return_value.parse.assert_called_once()
            captured = json.loads(message.split("Same-call semantic request: ", 1)[1])
            self.assertEqual(captured["geographic_scope"], "Canada")
            self.assertEqual(captured["intent"], "county_ranking")
            self.assertNotIn("explanation", captured)
            self.assertNotIn("not logged", message)

    def test_explicit_age_comparison_normalization_and_fail_closed(self):
        from ai.openai_semantic_parser import OpenAISemanticParser
        from ai.request_policy import apply_request_policy
        parser = OpenAISemanticParser.__new__(OpenAISemanticParser)
        parser.model = "offline-fixture"
        parser.client = Mock()
        question = ("Compare CDC PLACES diabetes prevalence with the IHME type 2 "
                    "diabetes YLL disparity between ages 60 to 64 and ages 80 to 84 "
                    "across U.S. counties in 2019.")
        data = dict(intent="demographic_disparity", confidence=0.96, county_name=None,
                    cause_name="type 2 diabetes", year=2019, start_year=None, end_year=None,
                    demographic_dimension=None, demographic_groups=[], direction="compare",
                    geographic_scope=None, evidence_domain="PLACES_IHME", needs_clarification=False,
                    clarification_question=None, explanation="", multidimensional=None)
        def parse(text=question, **changes):
            parser.client.responses.create.return_value = SimpleNamespace(
                output_text=json.dumps(dict(data, **changes)), model="offline-fixture")
            return parser.parse(ResearchQuestion(text))
        def population(age):
            return dict(sex=None, age=age, race_ethnicity=None, rurality=None)
        md = dict(fixed_sex=None, fixed_age=None, fixed_race_ethnicity=None,
                  comparison_dimension="age", group_a=population("60 to 64"),
                  group_b=population("80-84"), rurality_grouping=None, rurality_filter=None,
                  state_name=None, operation="compare_groups")
        # The observed omission, literal aliases, and exact alternate encoding.
        for changes in ({}, {"demographic_dimension": "Age group",
                              "demographic_groups": ["60 to 64", "80 to 84"]},
                        {"multidimensional": md}):
            req = parse(**changes)
            self.assertEqual(req.demographic_dimension, "Age group")
            self.assertEqual(req.demographic_groups, ["60-64", "80-84"])
            self.assertIsNone(req.multidimensional)
            self.assertEqual(req.evidence_domain, "PLACES_IHME")
            self.assertEqual(req.cause_name, "type 2 diabetes")
            self.assertEqual(req.year, 2019)
            self.assertEqual(apply_request_policy(req).decision.value, "execute")
        # Generalization beyond the qualification question.
        req = parse("Compare IHME stroke between ages 35-39 and 55 to 59 in 2019.",
                    cause_name="stroke", evidence_domain="IHME")
        self.assertEqual(req.demographic_groups, ["35-39", "55-59"])
        self.assertEqual(apply_request_policy(req).decision.value, "execute")
        # A partial, contradictory or genuinely multidimensional extraction must
        # not be overwritten. An explicit clarification must remain unresolved.
        for changes in (
                {"demographic_dimension": "Age group", "demographic_groups": ["60-64"]},
                {"demographic_dimension": "Age group", "demographic_groups": ["65-69", "80-84"]},
                {"multidimensional": dict(md, fixed_sex="Female")},
                {"multidimensional": dict(md, state_name="Wisconsin")},
                {"multidimensional": dict(md, group_a=population("65-69"))},
                {"needs_clarification": True, "clarification_question": "Clarify the comparison."},
                {"evidence_domain": "PLACES"}):
            req = parse(**changes)
            self.assertNotEqual(apply_request_policy(req).decision.value, "execute")
        for text in (
                question.replace("between ages", "among women between ages"),
                question.replace("between ages", "among women between ages").replace(" to ", " — "),
                question.replace("between ages", "among Black residents between ages"),
                question.replace("across U.S. counties", "across rural counties"),
                question.replace("across U.S. counties", "and ages 90-94 across U.S. counties"),
                question.replace("between ages", "not between ages"),
                question.replace("80 to 84", "60 to 64"),
                question.replace("80 to 84", "62 to 66"),
                question.replace("80 to 84", "84 to 80")):
            req = parse(text)
            self.assertIsNone(req.demographic_dimension)
            self.assertEqual(req.demographic_groups, [])
            self.assertNotEqual(apply_request_policy(req).decision.value, "execute")

    def test_disparity_provider_stays_subject_to_independent_entailment(self):
        from ai.models import InterpretationInput, EvidenceClaim, EntailmentJudgment, EntailmentLabel
        from ai.openai_interpretation_provider import OpenAIInterpretationProvider
        from ai.entailment_judge import EntailmentJudgeError, validate_model_entailment
        claims = [EvidenceClaim("disparity.context", "The comparison uses county-level YLL rates.", "resolved_context"),
                  EvidenceClaim("disparity.direction_counts", "Group A had the higher estimated rate in 2 counties.", "deterministic_interpretation"),
                  EvidenceClaim("disparity.counties_compared", "Three counties had complete estimates.", "deterministic_interpretation")]
        input_ = InterpretationInput(ResearchQuestion("Compare groups"), AnalysisIntent.DEMOGRAPHIC_DISPARITY, claims)
        provider = OpenAIInterpretationProvider.__new__(OpenAIInterpretationProvider)
        provider.model = "offline-fixture"
        provider.client = Mock()
        provider.client.responses.create.return_value = SimpleNamespace(model="offline-fixture", output_text=json.dumps({
            "direct_answer":{"text":claims[0].text+" "+claims[1].text,"supporting_claim_ids":[c.claim_id for c in claims[:2]]},
            "interpretation":[{"text":claims[2].text,"supporting_claim_ids":[claims[2].claim_id]}],
            "limitations":[], "follow_up_questions":[], "warnings":[]}))
        result = provider.interpret(input_)
        instructions = provider.client.responses.create.call_args.kwargs["instructions"]
        self.assertIn("Copy complete relevant claim sentences verbatim", instructions)
        self.assertIn("disparity.places_prevalence_context", instructions)
        judge = Mock()
        for label in (EntailmentLabel.UNSUPPORTED, EntailmentLabel.CONTRADICTED):
            judge.judge.return_value = EntailmentJudgment(label, "Synthetic refusal")
            with self.assertRaises(EntailmentJudgeError):
                validate_model_entailment(input_, result, judge=judge)
        judge.judge.return_value = EntailmentJudgment(EntailmentLabel.ENTAILED, "Synthetic pass")
        self.assertIs(validate_model_entailment(input_, result, judge=judge), result)

    def test_no_activation(self):
        from ai.capabilities import CAPABILITIES
        for key in ("sex_age","sex_rurality","age_rurality"):
            self.assertEqual(CAPABILITIES[key].state.value,"planned_non_executable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
