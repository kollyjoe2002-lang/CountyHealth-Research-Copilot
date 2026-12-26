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

    def test_no_activation(self):
        from ai.capabilities import CAPABILITIES
        for key in ("sex_age","sex_rurality","age_rurality"):
            self.assertEqual(CAPABILITIES[key].state.value,"planned_non_executable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
