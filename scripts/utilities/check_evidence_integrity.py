"""Packet 2 offline tests. No live credentials, warehouse or activation."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import sys
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.utilities.check_constraint_safety import request, plan_for
from ai.models import AnalysisIntent as I, EvidenceBundle, EvidenceItem, ResearchQuestion
from ai.constraint_contract import bind_catalog_resolution, ConstraintViolation, _PARAMS
from ai.conversation_contracts import FailureReason as R
from ai.conversation_state import TurnParser, snapshot, restore, removal
from ai.evidence_integrity import issue_receipt, verify_receipt, inspect_item
from ai.executor import execute_plan
from ai.request_policy import apply_request_policy
from ai.models import RequestPolicyDecision as D

IDS = {"county":"55079", "cause":494, "measure":"STROKE", "group_a":1, "group_b":2}
CTX = {"county":"fips", "cause":"cause_id", "measure":"places_measure_id", "group_a":"group_a_id", "group_b":"group_b_id"}

CASES = [
    request("IHME stroke in Milwaukee County in 2019"),
    request("CDC PLACES stroke prevalence in Milwaukee County in 2019", evidence_domain="PLACES"),
    request("Profile of Milwaukee County in 2019", I.COUNTY_PROFILE, cause_name=None),
    request("How has stroke changed in Milwaukee County from 2018 to 2019?", I.TREND_COMPARISON, year=None, start_year=2018,end_year=2019),
    request("Compare CDC PLACES and IHME stroke trends in Milwaukee County from 2018 to 2019", I.TREND_COMPARISON, year=None,start_year=2018,end_year=2019,evidence_domain="PLACES_IHME"),
    request("Which counties have highest stroke burden?", I.COUNTY_RANKING,county_name=None,direction="highest"),
    request("Compare men and women for stroke", I.DEMOGRAPHIC_DISPARITY,county_name=None,demographic_dimension="Sex",demographic_groups=["Men","Women"]),
    request("Compare CDC PLACES and IHME stroke disparity by sex for men and women", I.DEMOGRAPHIC_DISPARITY,county_name=None,demographic_dimension="Sex",demographic_groups=["Men","Women"],evidence_domain="PLACES_IHME"),
    request("Compare CDC PLACES and IHME stroke across rural and metropolitan counties", I.RURALITY_COMPARISON,county_name=None,evidence_domain="PLACES_IHME"),
]


def resolved(req):
    _, plan = plan_for(req)
    for step in plan.steps:
        for param, key in _PARAMS.get(step.function_name, {}).items():
            if key in IDS:
                step.parameters[param] = IDS[key]
                plan.resolved_context[CTX[key]] = IDS[key]
    plan.constraint_contract = bind_catalog_resolution(plan, plan.constraint_contract)
    return plan


def frames(fn, params):
    d = {k:v for k,v in params.items() if k in {"fips","cause_id","year","group_a_id","group_b_id","measure_id",
          "ihme_cause_id","ihme_year","places_measure_id","places_measurement_year"}}
    if fn in {"get_county_ranking","get_county_disparity_ranking","get_places_ihme_demographic_disparity_context"}:
        d["fips"] = "55079"
    if fn == "get_bmi_summary": d["metric"] = "obesity"
    if fn in {"get_top_causes","get_long_term_change"}: d["cause_id"] = 494
    if fn == "get_top_causes": d.update(lower=10.0,upper=14.0)
    if fn == "get_cause_trend": d["year"] = 2019
    if fn == "get_places_county_measure_trend": d.update(measurement_year=2019,carry_forward=False)
    if fn == "get_places_ihme_county_trend_context":
        d.update(analysis_year=2019,places_available=True,ihme_available=True,same_year_overlap=True,
                 places_age_adjusted_prevalence=4.0,ihme_yll_rate=12.0,
                 ihme_yll_lower=11.0,ihme_yll_upper=13.0)
    if fn == "get_places_ihme_demographic_disparity_context": d["ihme_dimension"] = params["dimension"]
    if fn == "get_places_ihme_rurality_comparison": d.update(rurality_group="Metro",rucc_source_year=2023)
    for col in ("value","yll_rate","yll_rate_2000","yll_rate_2019","age_adjusted_prevalence","group_a_value",
                "group_b_value","group_a_yll_rate","group_b_yll_rate","places_age_adjusted_prevalence",
                "mean_places_prevalence","mean_ihme_yll_rate"):
        d.setdefault(col,12.0)
    return pd.DataFrame([d])


def execute(plan):
    funcs = {fn: (lambda fn: lambda **p: frames(fn,p))(fn) for fn in plan.constraint_contract.route if not fn.startswith("filter_")}
    with patch.dict("ai.executor.APPROVED_FUNCTIONS", funcs):
        return execute_plan(plan)


class Integrity(unittest.TestCase):
    def test_all_nine_routes_return_receipts(self):
        for req in CASES:
            with self.subTest(req=req.question.raw_text):
                plan = resolved(req)
                bundle = execute(plan)
                verify_receipt(bundle,plan,required=True)
                self.assertTrue(bundle.receipt.observations)
                self.assertEqual(bundle.receipt.contract,plan.constraint_contract)

    def test_export_qualification_identity_and_provenance(self):
        from ai.exporter import build_docx_document
        from ai.report_writer import write_research_report, report_to_markdown
        from scripts.utilities.check_ai_exporter import validate_export_identity
        req = request("Tell me about Albany County, Wyoming.", I.COUNTY_PROFILE,
                      county_name="Albany County, Wyoming", cause_name=None)
        with patch.dict(IDS, {"county":"56001"}):
            plan = resolved(req)
        plan.resolved_context["location_name"] = "Albany County (Wyoming)"
        plan.constraint_contract = bind_catalog_resolution(plan, plan.constraint_contract)
        def profile_rows(fn, **params):
            df = frames(fn, params)
            if fn == "get_bmi_summary":
                df = df.assign(metric="mean bmi", value=28.5, lower=27.0, upper=30.0)
            elif fn == "get_top_causes":
                df = df.assign(county_cause_rank=1, cause_name="Stroke", lower=10.0, upper=14.0, national_county_rank=2, burden_percentile=90.0)
            elif fn == "get_long_term_change":
                df = df.assign(cause_name="Stroke", yll_rate_2000=11.0, yll_rate_2019=12.0, absolute_change_2000_2019=1.0, percent_change_2000_2019=9.09, trend_direction="Increase")
            return df
        funcs = {fn: (lambda fn: lambda **p: profile_rows(fn, **p))(fn)
                 for fn in plan.constraint_contract.route}
        with patch.dict("ai.executor.APPROVED_FUNCTIONS", funcs):
            bundle = execute_plan(plan)
        report = write_research_report(bundle)
        document = build_docx_document(report)
        markdown = report_to_markdown(report)
        validate_export_identity(bundle, report, document, markdown)
        with self.assertRaises(AssertionError):
            validate_export_identity(bundle, report, document, markdown.replace("We analyzed (verified execution)", ""))
        document.paragraphs[0].text = "Wrong population or title"
        with self.assertRaises(AssertionError):
            validate_export_identity(bundle, report, document, markdown)

    def test_wrong_geography_cause_year_groups_and_measure(self):
        for req in CASES:
            plan = resolved(req)
            bundle = execute(plan)
            for item in bundle.items:
                for col in ("fips","cause_id","year","measure_id","measurement_year","group_a_id","group_b_id","ihme_cause_id","places_measure_id","ihme_year","places_measurement_year"):
                    if col not in item.data: continue
                    # National county universe doesn't bind an individual FIPS.
                    if col in {"fips", "cause_id"} and col not in item.parameters: continue
                    with self.subTest(fn=item.source_function,col=col):
                        bad = item.data.copy()
                        bad[col] = "99999" if isinstance(bad[col].iloc[0],str) else 99999
                        with self.assertRaises(ConstraintViolation):
                            inspect_item(replace(item,data=bad))

    def test_missing_duplicate_empty_and_cross_source_flags(self):
        bundle = execute(resolved(CASES[0]))
        item = bundle.items[0]
        for df in (item.data.drop(columns=["fips"]),pd.concat([item.data,item.data]),item.data.iloc[:0]):
            with self.assertRaises(ConstraintViolation): inspect_item(replace(item,data=df))
        item = execute(resolved(CASES[4])).items[0]
        bad = item.data.assign(places_available=False)
        with self.assertRaises(ConstraintViolation): inspect_item(replace(item,data=bad))
        bad = item.data.assign(places_available=False,places_age_adjusted_prevalence=None,same_year_overlap=False)
        with self.assertRaises(ConstraintViolation) as cm: inspect_item(replace(item,data=bad))
        self.assertIs(cm.exception.reason,R.DATA_UNAVAILABLE)

    def test_receipt_detects_mutation_and_removal(self):
        plan = resolved(CASES[0])
        for mutation in (
            lambda b: setattr(b.items[0], "data", b.items[0].data.assign(value=999)),
            lambda b: b.context.update(cause_name="Unrelated disease"),
            lambda b: b.items[0].parameters.update(year=2018),
            lambda b: setattr(b,"receipt",None),
            lambda b: setattr(b,"receipt",replace(b.receipt,executed=(("Operation","Wrong"),))),
        ):
            bundle = execute(plan)
            mutation(bundle)
            with self.assertRaises(ConstraintViolation): verify_receipt(bundle,required=True)

    def test_wrong_route_or_question(self):
        plan = resolved(CASES[0])
        b = execute(plan)
        with self.assertRaises(ConstraintViolation):
            issue_receipt(plan,replace(b,question=ResearchQuestion("Another question")))
        with self.assertRaises(ConstraintViolation):
            issue_receipt(plan,replace(b,items=[replace(b.items[0],source_function="get_county_ranking")]))

    def test_confirmed_population_removal_retains_other_constraints(self):
        req = request("IHME stroke among women in Milwaukee County in 2019",
                      demographic_dimension="Sex",demographic_groups=["Women"])
        parser = TurnParser(None,req)
        prior = parser.parse(ResearchQuestion("now for everyone"))
        self.assertTrue(parser.merge_conflict)
        self.assertEqual(prior.demographic_groups,["Women"])
        proposal = restore(parser.proposal)
        self.assertEqual(proposal.demographic_groups,[])
        self.assertIn("Milwaukee County",proposal.question.raw_text)
        self.assertEqual(proposal.year,2019)
        self.assertEqual(proposal.evidence_domain,"IHME")
        self.assertTrue(proposal.constraint_changes)
        accepted = TurnParser(None, req, proposed=parser.proposal).parse(ResearchQuestion("confirm change"))
        self.assertIs(apply_request_policy(accepted).decision,D.EXECUTE)
        b = execute(resolved(accepted))
        self.assertTrue(any(k=="Confirmed request change" for k,v in b.receipt.executed))

    def test_cancel_and_uncertain_removal(self):
        req = request("IHME stroke among women in Milwaukee County in 2019",
                      demographic_dimension="Sex",demographic_groups=["Women"])
        p = TurnParser(None, req); p.parse(ResearchQuestion("now for everyone"))
        cancelled = TurnParser(None,req,proposed=p.proposal)
        r = cancelled.parse(ResearchQuestion("cancel change"))
        self.assertEqual(r.demographic_groups,["Women"])
        self.assertIsNone(cancelled.proposal)
        self.assertIsNone(removal(replace(req,question=ResearchQuestion("Stroke among women and children")), "now for everyone"))
        self.assertIsNone(removal(CASES[6],"now for everyone"))

    def test_year_clear_requires_new_year(self):
        p = TurnParser(None,CASES[0])
        p.parse(ResearchQuestion("clear year"))
        r = TurnParser(None,CASES[0],proposed=p.proposal).parse(ResearchQuestion("confirm change"))
        self.assertIsNone(r.year)
        from ai.conversation_state import conversation_preflight
        self.assertIs(conversation_preflight(r).failure_reason,R.YEAR_REQUIRED)

    def test_conflict_cannot_execute_even_if_preflight_wants_source(self):
        from ai.conversation_state import run_research_turn, ResearchState
        from ai.capabilities import REGISTRY_VERSION
        from ai.conversation_contracts import CapabilityCatalog
        req = replace(CASES[0],evidence_domain=None)
        catalog = CapabilityCatalog()
        state = ResearchState(snapshot(req),REGISTRY_VERSION,catalog.fingerprint,100,1)
        with patch("ai.research_assistant.execute_plan") as fn, patch("ai.research_assistant.persist_research_telemetry"):
            turn = run_research_turn("2018",state=state,now=101,capability_catalog=catalog)
            self.assertIs(turn.response.reason,R.CONTRADICTORY_FOLLOW_UP)
            fn.assert_not_called()

    def test_report_identity_and_export_checks(self):
        from ai.report_writer import write_research_report, verify_report, report_to_markdown
        from ai.exporter import build_docx_document
        plan = resolved(CASES[0]); bundle = execute(plan)
        with patch("ai.report_writer.interpret_evidence",return_value=["Verified estimate."]), \
             patch("ai.report_writer._methods_text",return_value="Deterministic source estimate."), \
             patch("ai.report_writer._limitations",return_value=["Source scope is limited."]), \
             patch("ai.exporter._add_research_figure"):
            report = write_research_report(bundle)
            verify_report(report,required=True)
            self.assertIn("We analyzed (verified execution)",report_to_markdown(report))
            doc = build_docx_document(report,include_evidence_tables=False)
            self.assertIn("We analyzed (verified execution)",[p.text for p in doc.paragraphs])
            for field,value in (("title","Women only"),("findings",["Tampered"]),("question","Unrelated")):
                with self.assertRaises(ConstraintViolation): report_to_markdown(replace(report,**{field:value}))
        with patch("ai.report_writer.interpret_evidence",return_value=["Verified estimate."]), \
             patch("ai.report_writer._methods_text",return_value="High BMI attributable burden."), \
             patch("ai.report_writer._limitations",return_value=[]):
            report = write_research_report(bundle)
            with self.assertRaises(ConstraintViolation): report_to_markdown(report)
            with self.assertRaises(ConstraintViolation): build_docx_document(report)

    def test_actual_disparity_query_projects_orientation_and_ids(self):
        import duckdb
        from app import data_access as data
        with duckdb.connect(":memory:") as db:
            db.execute("CREATE SCHEMA ihme; CREATE SCHEMA analytics")
            db.execute("CREATE TABLE ihme.burden(fips VARCHAR, cause_id INT, year INT, measure_id INT, metric_id INT, sex_id INT, race_id INT, age_group_id INT, val DOUBLE, lower DOUBLE, upper DOUBLE)")
            db.execute("CREATE TABLE analytics.vw_current_county_lookup(fips VARCHAR,location_name VARCHAR)")
            db.execute("INSERT INTO analytics.vw_current_county_lookup VALUES ('55079','Milwaukee County')")
            db.execute("INSERT INTO ihme.burden VALUES ('55079',494,2019,4,3,1,1,38,20,18,22), ('55079',494,2019,4,3,2,1,38,10,8,12), ('55079',494,2018,4,3,1,1,38,99,90,100), ('55079',494,2019,4,3,1,2,38,99,90,100)")
            with patch("app.data_access.run_query", side_effect=lambda sql,p: db.execute(sql,p).fetchdf()):
                df = data.get_county_disparity_ranking.__wrapped__(494,2019,"Sex",1,2)
                reversed_df = data.get_county_disparity_ranking.__wrapped__(494,2019,"Sex",2,1)
            self.assertEqual(df[["cause_id","year","group_a_id","group_b_id","absolute_gap"]].iloc[0].tolist(),[494,2019,1,2,10])
            self.assertEqual(reversed_df[["group_a_id","group_b_id","absolute_gap"]].iloc[0].tolist(),[2,1,-10])

    def test_actual_profile_and_trend_sql_projections(self):
        import duckdb
        from app import data_access as data
        with duckdb.connect(":memory:") as db:
            db.execute("CREATE SCHEMA analytics")
            db.execute("CREATE TABLE analytics.vw_county_rankings_display(fips VARCHAR,year INT,county_display_order INT,cause_id INT,cause_name VARCHAR,yll_rate DOUBLE,lower DOUBLE,upper DOUBLE,national_county_rank INT,national_display_order INT,counties_with_estimate INT,burden_percentile DOUBLE,county_cause_rank INT)")
            db.execute("INSERT INTO analytics.vw_county_rankings_display VALUES ('55079',2019,1,494,'Stroke',20,18,22,1,1,2,99,1), ('01001',2019,1,494,'Stroke',999,990,1000,2,2,2,1,1)")
            db.execute("CREATE TABLE analytics.dim_cause(cause_id INT,include_in_top_cause_ranking BOOLEAN); INSERT INTO analytics.dim_cause VALUES (494,TRUE)")
            db.execute("CREATE TABLE analytics.vw_current_county_cause_change_2000_2019(fips VARCHAR,cause_id INT,cause_name VARCHAR,yll_rate_2000 DOUBLE,yll_rate_2019 DOUBLE,absolute_change_2000_2019 DOUBLE,percent_change_2000_2019 DOUBLE,trend_direction VARCHAR)")
            db.execute("INSERT INTO analytics.vw_current_county_cause_change_2000_2019 VALUES ('55079',494,'Stroke',10,20,10,100,'increase')")
            with patch("app.data_access.run_query", side_effect=lambda sql,p: db.execute(sql,p).fetchdf()):
                top = data.get_top_causes.__wrapped__("55079",2019)
                trend = data.get_cause_trend.__wrapped__("55079",494)
                long = data.get_long_term_change.__wrapped__("55079")
            self.assertEqual(top[["fips","year","yll_rate"]].iloc[0].tolist(),["55079",2019,20])
            self.assertEqual(trend[["fips","year","yll_rate"]].iloc[0].tolist(),["55079",2019,20])
            self.assertEqual(long[["fips","yll_rate_2000","yll_rate_2019"]].iloc[0].tolist(),["55079",10,20])

    def test_cross_source_join_never_fabricates_county(self):
        from app import data_access as data
        places = pd.DataFrame([dict(measurement_year=2019,fips="55079",geography_name="Milwaukee",
          measure_id="STROKE",measure_name="Stroke",unit="%",release_year=2020,age_adjusted_prevalence=4.,
          age_adjusted_ci_lower=3.,age_adjusted_ci_upper=5.,carry_forward=False)])
        ihme = pd.DataFrame([dict(year=2018,fips="55079",cause_id=494,cause_name="Stroke",yll_rate=12.,
          lower=11.,upper=13.,national_county_rank=1,burden_percentile=99.)])
        with patch("app.data_access.get_places_county_measure_trend",return_value=places), \
             patch("app.data_access.get_cause_trend",return_value=ihme):
            df = data.get_places_ihme_county_trend_context.__wrapped__("55079","STROKE",494)
            self.assertEqual(df.fips.tolist(),["55079","55079"])
            self.assertEqual(df.analysis_year.tolist(),[2018,2019])
        with patch("app.data_access.get_places_county_measure_trend",return_value=places), \
             patch("app.data_access.get_cause_trend",return_value=ihme.assign(fips="01001")):
            with self.assertRaises(ConstraintViolation):
                data.get_places_ihme_county_trend_context.__wrapped__("55079","STROKE",494)

    def test_rurality_summary_uses_verified_source_keys(self):
        from app import data_access as data
        frame = pd.DataFrame([dict(fips="55079",rucc_code=1,rucc_source_year=2023,places_measure_id="STROKE",
            places_measurement_year=2019,ihme_cause_id=494,ihme_year=2019,
            places_age_adjusted_prevalence=4.,ihme_yll_rate=12.)])
        with patch("app.data_access.get_places_ihme_county_context",return_value=frame):
            df = data.get_places_ihme_rurality_comparison.__wrapped__("STROKE",2019,494,2019)
            self.assertEqual(df.iloc[0][["places_measure_id","ihme_cause_id","mean_ihme_yll_rate"]].tolist(),["STROKE",494,12.])
        for bad in (frame.assign(ihme_cause_id=999),frame.assign(rucc_source_year=2013),pd.concat([frame,frame])):
            with patch("app.data_access.get_places_ihme_county_context",return_value=bad):
                with self.assertRaises(ConstraintViolation):
                    data.get_places_ihme_rurality_comparison.__wrapped__("STROKE",2019,494,2019)

    def test_cross_source_disparity_preserves_observed_orientation(self):
        from app import data_access as data
        df = pd.DataFrame([dict(fips="55079",location_name="Milwaukee",cause_id=494,year=2019,
            group_a_id=1,group_b_id=2,group_a_value=20.,group_a_lower=18.,group_a_upper=22.,
            group_b_value=10.,group_b_lower=8.,group_b_upper=12.,absolute_gap=10.,
            absolute_gap_magnitude=10.,relative_gap_percent=100.)])
        places = pd.DataFrame([dict(fips="55079",places_location_name="Milwaukee",places_measure_id="STROKE",
            places_measure_name="Stroke",places_measurement_year=2019,places_age_adjusted_prevalence=4.,
            places_ci_lower=3.,places_ci_upper=5.)])
        rucc = pd.DataFrame([dict(fips="55079",rucc_code=1,metro_status="Metro",adjacency_status="Metro")])
        groups = pd.DataFrame([dict(group_id=1,group_name="Male"),dict(group_id=2,group_name="Female")])
        for disparity, expected_failure in ((df,False),(df.assign(group_a_id=2),True)):
            with patch("app.data_access.get_county_disparity_ranking",return_value=disparity), \
                 patch("app.data_access.get_disparity_groups",return_value=groups), \
                 patch("app.data_access.run_query",side_effect=[places,rucc]):
                if expected_failure:
                    with self.assertRaises(ConstraintViolation):
                        data.get_places_ihme_demographic_disparity_context.__wrapped__("Sex",1,2,"STROKE",2019,494,2019)
                else:
                    output=data.get_places_ihme_demographic_disparity_context.__wrapped__("Sex",1,2,"STROKE",2019,494,2019)
                    self.assertEqual(output[["ihme_cause_id","ihme_year","group_a_id","group_b_id","signed_yll_gap"]].iloc[0].tolist(),[494,2019,1,2,10.])

    def test_followup_unparsed_population_cue_is_not_lost(self):
        from ai.models import SemanticAnalysisRequest
        from scripts.utilities.check_conversational_core import Parser
        delta = SemanticAnalysisRequest(ResearchQuestion("Use 2018 among women"), I.UNKNOWN, 1., year=2018)
        p = TurnParser(Parser(delta),CASES[0]); p.parse(delta.question)
        r = TurnParser(None,CASES[0],proposed=p.proposal).parse(ResearchQuestion("confirm change"))
        self.assertIn("among women",r.question.raw_text)
        self.assertIs(apply_request_policy(r).failure_reason,R.POPULATION_CONSTRAINT_UNSUPPORTED)

    def test_narrative_fingerprint_changes_with_result(self):
        from ai.models import InterpretationInput, InterpretationResult, GroundedAnswer
        from ai.evidence_integrity import interpretation_digest
        b = execute(resolved(CASES[0]))
        inp = InterpretationInput(b.question,b.intent,[])
        result = InterpretationResult(GroundedAnswer("Validated",[]),[],[],[])
        before = interpretation_digest(b,inp,result)
        result.direct_answer = GroundedAnswer("Changed",[])
        self.assertNotEqual(before,interpretation_digest(b,inp,result))

    def test_pipeline_rejects_mismatched_evidence_before_interpretation(self):
        from ai.research_assistant import run_research_assistant
        from scripts.utilities.check_conversational_core import Parser
        req = CASES[0]; plan = resolved(req); b = execute(plan)
        b.items[0].data = b.items[0].data.assign(fips="01001")
        with patch("ai.research_assistant.resolve_plan",return_value=plan), \
             patch("ai.research_assistant.execute_plan",return_value=b), \
             patch("ai.research_assistant.interpret_evidence_bundle") as interpreter, \
             patch("ai.research_assistant.persist_research_telemetry"):
            outcome = run_research_assistant(req.question.raw_text,semantic_parser=Parser(req),conversation_mode=True)
            self.assertIs(outcome.failure_reason,R.EVIDENCE_CONSTRAINT_MISMATCH)
            self.assertIsNone(outcome.evidence_bundle)
            interpreter.assert_not_called()

    def test_verified_figure_does_not_bypass_source_language_guard(self):
        import matplotlib.pyplot as plt
        from ai.figures import build_evidence_figure, FigureGenerationError
        b = execute(resolved(CASES[3]))
        fig, ax = plt.subplots()
        ax.set_title("High-BMI-attributable YLL")
        with patch.dict("ai.figures.FIGURE_BUILDERS",{b.intent:lambda _:fig}):
            with self.assertRaises(FigureGenerationError): build_evidence_figure(b)

    def test_modified_receipt_prevents_figure_and_claims(self):
        from ai.figures import build_evidence_figure
        from ai.evidence import build_evidence_claims
        bundle = execute(resolved(CASES[0]))
        bundle.items[0].data["value"] = 700
        for fn in (build_evidence_figure,build_evidence_claims):
            with self.assertRaises(ConstraintViolation): fn(bundle)


from scripts.utilities.test_partial_profile_contract import PartialProfile

if __name__ == "__main__":
    unittest.main(verbosity=2)
