"""Credential-free component, receipt, narrative and export adversarial tests."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.utilities.check_constraint_safety import request, plan_for
from ai.models import AnalysisIntent as I, EvidenceBundle, EvidenceItem
from ai.constraint_contract import bind_catalog_resolution, ConstraintViolation
from ai.evidence_integrity import prepare_profile, issue_receipt, verify_receipt, inspect_item
from ai.scientific_safety import PARTIAL_PROFILE
from ai.report_writer import write_research_report
from ai.interpreter import build_interpretation_input
from ai.interpretation_provider import DeterministicInterpretationProvider
from ai.interpretation_validator import validate_interpretation_result, InterpretationValidationError

def fixture():
    _, plan = plan_for(request("Profile of Milwaukee County in 2019", I.COUNTY_PROFILE, cause_name=None))
    for step in plan.steps:
        if "fips" in step.parameters:
            step.parameters["fips"] = "55079"
    plan.resolved_context.update(fips="55079", location_name="Milwaukee County (Wisconsin)")
    plan.constraint_contract = bind_catalog_resolution(plan, plan.constraint_contract)
    frames = {
        "get_bmi_summary": pd.DataFrame(dict(fips=["55079"]*3, year=[2019]*3,
            metric=["mean BMI","obesity","overweight"],value=[29.0,.4,.7],
            lower=[28.0,.39,.69],upper=[30.0,.41,.71])),
        "get_top_causes": pd.DataFrame(dict(fips=["55079"],year=[2019],cause_id=[543],
            cause_name=["WITHHELD_SENTINEL"],yll_rate=[111.958],lower=[-57.04],upper=[271.56],
            county_cause_rank=[1], national_county_rank=[1],burden_percentile=[100.])),
        "get_long_term_change": pd.DataFrame(dict(fips=["55079"],cause_id=[543],
            cause_name=["WITHHELD_SENTINEL"],yll_rate_2000=[10.],yll_rate_2019=[111.958],
            absolute_change_2000_2019=[101.958],percent_change_2000_2019=[1019.58],trend_direction=["Increase"])),
    }
    items = [EvidenceItem("table",s.function_name,frames[s.function_name],s.function_name,dict(s.parameters))
             for s in plan.steps if s.function_name in frames]
    return plan, EvidenceBundle(plan.question,plan.intent,items,context=dict(plan.resolved_context),receipt_required=True)

def seal(plan,bundle):
    prepare_profile(plan,bundle)
    bundle.receipt=issue_receipt(plan,bundle)
    verify_receipt(bundle,plan,required=True)
    return bundle

class PartialProfile(unittest.TestCase):
    def test_receipt_report_claims(self):
        plan,bundle=fixture()
        original=bundle.items[1].data.copy()
        with self.assertRaises(ConstraintViolation): inspect_item(bundle.items[1])
        seal(plan,bundle)
        self.assertEqual(original.lower.iloc[0],-57.04)
        self.assertEqual([i.data.shape for i in bundle.items][1:],[(0,0),(0,0)])
        self.assertEqual([i.withheld is not None for i in bundle.items],[False,True,True])
        report=write_research_report(bundle)
        self.assertTrue(report.title.startswith("Partial"))
        self.assertIn(PARTIAL_PROFILE,report.executive_summary)
        self.assertEqual(len(report.findings),3)
        inp=build_interpretation_input(bundle)
        self.assertIn(PARTIAL_PROFILE,inp.limitations)
        self.assertNotIn("WITHHELD_SENTINEL",str(report)+str(inp))
        self.assertNotIn("111.958",str(report)+str(inp))
        result=DeterministicInterpretationProvider().interpret(inp)
        validate_interpretation_result(inp,result)
        result=replace(result,direct_answer=replace(result.direct_answer,text=result.direct_answer.text+" The leading cause was cancer."))
        with self.assertRaises(InterpretationValidationError): validate_interpretation_result(inp,result)

    def test_bmi_reviewed_aliases_preserve_original_evidence(self):
        from ai.scientific_safety import bmi_interval_issue
        from ai.formatter import format_evidence_table
        from ai.semantic_entailment import validate_semantic_entailment
        from ai.exporter import build_docx_document
        from ai.report_writer import report_to_markdown
        from docx import Document
        import io
        for label in ("mean BMI", "mean bmi"):
            with self.subTest(label=label):
                p,b=fixture()
                b.items[0].data.loc[b.items[0].data.metric == "mean BMI","metric"]=label
                original=b.items[0].data.copy(deep=True)
                self.assertIsNone(bmi_interval_issue(original))
                seal(p,b)
                pd.testing.assert_frame_equal(b.items[0].data,original)
                rendered=format_evidence_table(b.items[0].source_function,b.items[0].data)
                self.assertEqual(list(rendered["Metric"]),
                                 ["Mean BMI","Obesity prevalence","Overweight prevalence"])
                report=write_research_report(b)
                inp=build_interpretation_input(b)
                result=DeterministicInterpretationProvider().interpret(inp)
                validate_interpretation_result(inp,result)
                validate_semantic_entailment(inp,result)
                markdown=report_to_markdown(report)
                buffer=io.BytesIO()
                build_docx_document(report).save(buffer)
                buffer.seek(0)
                doc=Document(buffer)
                text=" ".join([paragraph.text for paragraph in doc.paragraphs]+
                              [cell.text for table in doc.tables for row in table.rows for cell in row.cells])
                for output in (markdown,text):
                    self.assertIn(PARTIAL_PROFILE,output)
                    self.assertIn("Mean BMI",output)
                    self.assertIn("40.0%",output)
                    self.assertNotIn("WITHHELD_SENTINEL",output)
                pd.testing.assert_frame_equal(b.items[0].data,original)

    def test_bmi_metric_identity_fail_closed(self):
        from ai.scientific_safety import bmi_interval_issue
        for labels in (
            ["mean BMI","mean bmi","obesity"],
            ["mean BMI","obesity","obesity"],
            ["mean BMI","obesity","unknown"],
            ["MEAN BMI","obesity","overweight"],
            ["mean BMI ","obesity","overweight"],
            [None,"obesity","overweight"],
            [123,"obesity","overweight"],
        ):
            with self.subTest(labels=labels):
                p,b=fixture()
                b.items[0].data["metric"]=labels
                self.assertIsNotNone(bmi_interval_issue(b.items[0].data))
                with self.assertRaises(ConstraintViolation): seal(p,b)

    def test_bmi_numeric_and_shape_guard_unchanged(self):
        from ai.scientific_safety import bmi_interval_issue
        for mutate in (
            lambda f:f.assign(lower=[float("nan"),.39,.69]),
            lambda f:f.assign(upper=[float("inf"),.41,.71]),
            lambda f:f.assign(upper=[30.,1.01,.71]),
            lambda f:f.assign(lower=[30.,.39,.69]),
            lambda f:f.assign(value=[-1.,.4,.7]),
            lambda f:f.assign(value=["29",.4,.7]),
            lambda f:f.iloc[:2].copy(),
            lambda f:pd.concat([f,f[["metric"]]],axis=1),
        ):
            p,b=fixture()
            b.items[0].data=mutate(b.items[0].data)
            self.assertIsNotNone(bmi_interval_issue(b.items[0].data))
            with self.assertRaises(ConstraintViolation): seal(p,b)

    def test_mutations_reject(self):
        for mutate in (
            lambda b: b.items.pop(),
            lambda b: setattr(b.items[1],"withheld",None),
            lambda b: setattr(b.items[1],"data",pd.DataFrame({"secret":[1]})),
            lambda b: setattr(b.items[1],"withheld",replace(b.items[1].withheld,digest="0"*64)),
            lambda b: setattr(b,"receipt",None),
        ):
            p,b=fixture();seal(p,b);mutate(b)
            with self.assertRaises(ConstraintViolation): verify_receipt(b)

    def test_nonqualifying_reject(self):
        for mutate in (
            lambda b: b.items[0].data.__setitem__("upper",[30.,.41,1.2]),
            lambda b: b.items[1].data.__setitem__("fips","99999"),
            lambda b: b.items[2].data.__setitem__("fips","99999"),
            lambda b: b.items[1].data.__setitem__("upper",None),
            lambda b: b.items[1].data.__setitem__("yll_rate",-1.),
            lambda b: b.items[0].data.__setitem__("metric",["mean bmi","obesity","obesity"]),
            lambda b: setattr(b.items[1],"data",pd.concat([b.items[1].data]*2)),
        ):
            p,b=fixture();mutate(b)
            with self.assertRaises(ConstraintViolation): seal(p,b)

    def test_valid_profile_unchanged(self):
        p,b=fixture();b.items[1].data["lower"]=1.
        seal(p,b)
        self.assertFalse(any(i.withheld for i in b.items))
        self.assertFalse(b.receipt.title.startswith("Partial"))

    def test_semantic_boundary(self):
        from ai.semantic_entailment import validate_semantic_entailment
        p,b=fixture();seal(p,b)
        inp=build_interpretation_input(b)
        validate_semantic_entailment(inp,DeterministicInterpretationProvider().interpret(inp))

    def test_executor_boundary(self):
        from ai.executor import execute_plan
        from unittest.mock import patch
        p,b=fixture()
        funcs = {i.source_function:(lambda frame: lambda **kwargs: frame.copy())(i.data)
                 for i in b.items}
        with patch.dict("ai.executor.APPROVED_FUNCTIONS",funcs):
            result=execute_plan(p)
        verify_receipt(result,p,required=True)
        self.assertEqual([i.withheld is not None for i in result.items],[False,True,True])

    def test_read_only_scope_counts(self):
        import duckdb
        from scripts.utilities.v1_4_lineage_audit import profile_interval_scope
        with duckdb.connect(":memory:") as conn:
            conn.execute("CREATE SCHEMA analytics")
            conn.execute("CREATE TABLE analytics.dim_cause(cause_id INT,include_in_top_cause_ranking BOOL)")
            conn.execute("INSERT INTO analytics.dim_cause VALUES (1,true),(2,true),(3,false)")
            conn.execute("CREATE TABLE analytics.vw_county_rankings_display(fips VARCHAR,year INT,cause_id INT,cause_name VARCHAR,yll_rate DOUBLE,lower DOUBLE,upper DOUBLE)")
            conn.execute("INSERT INTO analytics.vw_county_rankings_display VALUES ('55079',2019,1,'A',10,-1,20),('55079',2019,2,'B',5,1,10),('56001',2019,1,'A',10,NULL,20),('04027',2019,1,'A',10,1,20),('04027',2019,3,'C',10,-2,20)")
            row=profile_interval_scope(conn)["annual_counts"][0]
            self.assertEqual((row["returned_county_profiles"],row["profiles_with_signed_bounds"],row["profiles_with_other_invalid_bounds"],row["profiles_eligible_for_bmi_check"]),(3,1,1,1))

    def test_extraction_renderer_boundaries(self):
        from ai.exporter import build_docx_document
        from ai.report_writer import report_to_markdown
        from ai.figures import build_evidence_figure, FigureGenerationError
        p,b=fixture();seal(p,b)
        report=write_research_report(b)
        markdown=report_to_markdown(report)
        doc=build_docx_document(report)
        text=" ".join(p.text for p in doc.paragraphs)+" "+markdown
        self.assertIn(PARTIAL_PROFILE,text)
        self.assertNotIn("WITHHELD_SENTINEL",text)
        self.assertNotIn("111.958",text)
        with self.assertRaises(FigureGenerationError): build_evidence_figure(b)

if __name__=="__main__":
    unittest.main(verbosity=2)
