"""Offline adversarial tests for release qualification expectations, not warehouse certification."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from ai.constraint_contract import ConstraintViolation, bind_catalog_resolution
from ai.conversation_contracts import FailureReason as R
from ai.executor import execute_plan
from ai.exporter import export_docx_bytes, export_markdown_bytes
from ai.figures import build_evidence_figure, export_evidence_figure_png, FigureGenerationError
from ai.interpreter import build_interpretation_input
from ai.models import AnalysisIntent as I
from ai.report_writer import write_research_report
from scripts.utilities.check_constraint_safety import request, plan_for
from scripts.utilities.test_partial_profile_contract import fixture, seal
from scripts.utilities.check_v1_export_figure_integration import extract_docx_text
from scripts.utilities.release_qualification_expectations import (
    assert_partial_profile, assert_withheld_figure, assert_interpretation_context,
    assert_partial_export, assert_signed_lineage, assert_signed_rejection,
    ExecutionTrace, SIGNED_CASES, INTERVAL_WARNING,
)
from scripts.utilities.check_v1_question_matrix import CASES, run_case


class Expectations(unittest.TestCase):
    def test_partial_contract_and_exports(self):
        p, b = fixture()
        seal(p, b)
        assert_partial_profile(b, p, fips="55079")
        original_context = dict(b.context)
        inp = build_interpretation_input(b)
        assert_interpretation_context(b, inp, original_context, partial=True)
        for builder in (build_evidence_figure, export_evidence_figure_png):
            assert_withheld_figure(builder, b)
        report = write_research_report(b)
        markdown = export_markdown_bytes(report).decode()
        docx = export_docx_bytes(report, include_evidence_tables=True)
        with ZipFile(BytesIO(docx)) as z:
            media = any(n.startswith("word/media/") for n in z.namelist())
        docx_text = extract_docx_text(docx)
        assert_partial_export(b, report, markdown, docx_text, has_media=media)
        for output in (markdown, docx_text, str(inp)):
            self.assertNotIn("WITHHELD_SENTINEL", output)
            self.assertNotIn("111.958", output)
        with self.assertRaises(AssertionError):
            assert_partial_export(b, report, markdown, docx_text, has_media=True)
        with self.assertRaises(AssertionError):
            assert_partial_export(b, report, "", docx_text, has_media=False)

    def test_partial_contract_rejects_wrong_scope_or_tampering(self):
        p,b=fixture()
        seal(p,b)
        with self.assertRaises(AssertionError):
            assert_partial_profile(b, p, fips="56001")
        for mutate in (
            lambda b: setattr(b, "receipt", None),
            lambda b: setattr(b.items[1], "withheld", None),
            lambda b: setattr(b.items[1], "data", pd.DataFrame({"leak":[1]})),
            lambda b: setattr(b.items[0], "data", b.items[0].data.iloc[:2]),
        ):
            p,b=fixture()
            seal(p,b)
            mutate(b)
            with self.assertRaises((AssertionError, ConstraintViolation)):
                assert_partial_profile(b, p, fips="55079")

    def test_figure_expectation_is_exact(self):
        def wrong(_):
            raise FigureGenerationError("unrelated")
        def infrastructure(_):
            raise RuntimeError("unrelated")
        with self.assertRaises(AssertionError):
            assert_withheld_figure(wrong, None)
        with self.assertRaises(AssertionError):
            assert_withheld_figure(lambda _: object(), None)
        with self.assertRaises(RuntimeError):
            assert_withheld_figure(infrastructure, None)

    def test_complete_profile_not_reclassified(self):
        p,b=fixture()
        b.items[1].data["lower"]=1.
        seal(p,b)
        with self.assertRaises((KeyError, AssertionError)):
            assert_partial_profile(b, p, fips="55079")
        inp=build_interpretation_input(b)
        assert_interpretation_context(b, inp, dict(b.context), partial=False)

    def test_context_mutation_and_cause_claims_rejected(self):
        p,b=fixture()
        seal(p,b)
        context=dict(b.context)
        inp=build_interpretation_input(b)
        with self.assertRaises(AssertionError):
            assert_interpretation_context(b, replace(inp, context=context), context, partial=True)
        with self.assertRaises(AssertionError):
            assert_interpretation_context(b, replace(inp, claims=[*inp.claims,
                SimpleNamespace(claim_id="profile.leading_cause")]), context, partial=True)
        b.context["unexpected"]=True
        with self.assertRaises(AssertionError):
            assert_interpretation_context(b, inp, context, partial=True)

    def test_signed_lineage_exact_not_blanket_rejection(self):
        spec=replace(SIGNED_CASES["T05"], last=2001, rows=2, signed=1)
        frame=pd.DataFrame(dict(fips=["06115"]*2, year=[2000,2001],
            cause_id=[456]*2, yll_rate=[10.,11.], lower=[-1.,2.], upper=[20.,21.]))
        raw=frame.rename(columns={"yll_rate":"val"}).assign(source_file=[
            f"IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_BURDEN_NEO_PANCREAS_{y}_BOTH_Y2026M03D18.CSV"
            for y in (2000,2001)])
        self.assertEqual(assert_signed_lineage(frame,raw,spec),1)
        for invalid in (
            frame.iloc[:1], frame.assign(lower=[0.,2.]), frame.assign(lower=[float("nan"),2.]),
            frame.assign(yll_rate=[-1.,11.]), frame.assign(fips="99999"),
            frame.assign(cause_id=543), frame.assign(year=[2000,2000]),
        ):
            with self.assertRaises(AssertionError):
                assert_signed_lineage(invalid,raw,spec)
        for invalid in (raw.iloc[1:], pd.concat([raw,raw.iloc[:1]]),
                        raw.assign(lower=[-2.,2.]), raw.assign(source_file="wrong.csv")):
            with self.assertRaises(AssertionError):
                assert_signed_lineage(frame,invalid,spec)

    def test_exact_plan_and_actual_guard(self):
        spec=SIGNED_CASES["T05"]
        req=request("Show pancreatic cancer trend in Yuba County, California from 2000 to 2019.",
            I.TREND_COMPARISON, county_name="Yuba County, California",
            cause_name="Pancreatic cancer", year=None,start_year=2000,end_year=2019)
        _,p=plan_for(req)
        p.resolved_context.update(fips=spec.fips, cause_id=spec.cause_id,
                                  location_name="Yuba County (California)",cause_name="Pancreatic cancer")
        for step in p.steps:
            if "fips" in step.parameters: step.parameters["fips"]=spec.fips
            if "cause_id" in step.parameters: step.parameters["cause_id"]=spec.cause_id
        p.constraint_contract=bind_catalog_resolution(p,p.constraint_contract)
        frame=pd.DataFrame(dict(fips=[spec.fips]*20, year=list(range(2000,2020)),
            cause_id=[456]*20,cause_name=["Pancreatic cancer"]*20,
            yll_rate=[10.]*20,lower=[-1.]*16+[1.]*4,upper=[20.]*20))
        trace=ExecutionTrace(execute_plan)
        with patch.dict("ai.executor.APPROVED_FUNCTIONS",{"get_cause_trend":lambda **_:frame.copy()}):
            with self.assertRaises(ConstraintViolation):
                trace.execute(p)
        out=SimpleNamespace(status="reject",semantic_request=req,
            failure_reason=R.EVIDENCE_CONSTRAINT_MISMATCH,
            policy_result=SimpleNamespace(failure_reason=R.EVIDENCE_CONSTRAINT_MISMATCH,reason=INTERVAL_WARNING),
            rejection_reason=INTERVAL_WARNING,evidence_bundle=None,interpretation_input=None,
            interpretation_result=None,interpretation_digest=None,ai_error=None)
        assert_signed_rejection(out,trace,spec,"trend_comparison")
        for attr,value in (("status","answer"),("failure_reason",R.INFRASTRUCTURE_UNAVAILABLE),
                           ("rejection_reason","other"),("evidence_bundle",object())):
            bad=SimpleNamespace(**vars(out)); setattr(bad,attr,value)
            with self.assertRaises(AssertionError):
                assert_signed_rejection(bad,trace,spec,"trend_comparison")
        with self.assertRaises(AssertionError):
            assert_signed_rejection(out,trace,replace(spec,cause_id=543),"trend_comparison")

    def test_matrix_infrastructure_not_safe_rejection(self):
        cases={c.case_id:c for c in CASES}
        self.assertEqual(len(CASES),46)
        self.assertEqual(set(SIGNED_CASES),{"T05","T07","R05"})
        self.assertTrue(all(cases[k].should_pass for k in SIGNED_CASES))
        for key in ("N01","T05","R05"):
            with patch("scripts.utilities.check_v1_question_matrix.run_research_assistant",
                       side_effect=RuntimeError("test infrastructure")):
                self.assertFalse(run_case(cases[key])[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
