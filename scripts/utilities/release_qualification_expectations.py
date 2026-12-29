"""Test-only expectations for the frozen qualification warehouse.

These assertions never modify evidence, broaden execution or authorize presentation.
"""
from dataclasses import dataclass
from math import isclose, isfinite

from ai.constraint_contract import ConstraintViolation, assert_plan_bindings
from ai.conversation_contracts import FailureReason
from ai.evidence_integrity import verify_receipt
from ai.figures import FigureGenerationError
from ai.scientific_safety import (
    INTERVAL_WARNING, LONG_TERM_WITHHELD, PARTIAL_PROFILE, bmi_interval_issue,
)

PROFILE_QUESTION = "Tell me about Albany County, Wyoming."
PROFILE_ROUTE = ("get_bmi_summary", "get_top_causes", "get_long_term_change")
BMI_CLAIMS = {"profile.mean_bmi", "profile.obesity_prevalence", "profile.overweight_prevalence"}
WITHHELD_FUNCTIONS = frozenset(PROFILE_ROUTE[1:])


def assert_partial_profile(bundle, plan=None, *, fips="56001"):
    verify_receipt(bundle, plan, required=True)
    assert bundle.intent.value == "county_profile"
    assert tuple(i.source_function for i in bundle.items) == PROFILE_ROUTE
    values = dict(bundle.receipt.executed)
    assert values["Completeness"] == "PARTIAL"
    assert values["County FIPS"] == fips and values["Period"] == "2019"
    assert values["Source"] == "IHME"
    assert PARTIAL_PROFILE in bundle.warnings
    bmi, top, change = bundle.items
    assert bmi.withheld is None and len(bmi.data) == 3
    assert bmi_interval_issue(bmi.data) is None
    for item, reason in ((top, INTERVAL_WARNING), (change, LONG_TERM_WITHHELD)):
        assert item.withheld is not None and item.withheld.reason == reason
        assert item.data.shape == (0, 0)
        assert item.withheld.rows > 0
    return WITHHELD_FUNCTIONS


def assert_withheld_figure(builder, bundle):
    try:
        builder(bundle)
    except FigureGenerationError as exc:
        assert str(exc) == INTERVAL_WARNING, "Wrong figure withholding reason"
    else:
        raise AssertionError("Unqualified partial-profile figure was presented")


def assert_interpretation_context(bundle, interpretation, original_context, *, partial):
    expected = dict(original_context)
    assert bundle.context == original_context
    if partial:
        expected["profile_partial"] = True
        ids = {claim.claim_id for claim in interpretation.claims}
        assert BMI_CLAIMS <= ids <= BMI_CLAIMS | {"profile.context", "source.ihme_provenance"}
        assert PARTIAL_PROFILE in interpretation.limitations
    assert interpretation.context == expected


def assert_partial_export(bundle, report, markdown, docx_text, *, has_media):
    assert report.title == bundle.receipt.title and report.title.startswith("Partial")
    assert len(report.findings) == 3
    assert not has_media, "Partial profile unexpectedly contains a figure"
    for text in (markdown, docx_text):
        assert PARTIAL_PROFILE in text
        for line in bundle.receipt.lines():
            assert line in text, "Missing verified execution disclosure"
        for finding in report.findings:
            assert finding in text


@dataclass(frozen=True)
class SignedCase:
    cause_id: int
    family: str
    fips: str | None
    first: int
    last: int
    rows: int
    signed: int


SIGNED_CASES = {
    "T05": SignedCase(456, "NEO_PANCREAS", "06115", 2000, 2019, 20, 16),
    "T07": SignedCase(543, "NEURO_DEMENTIA", "51001", 2000, 2019, 20, 20),
    "R05": SignedCase(456, "NEO_PANCREAS", None, 2019, 2019, 3124, 154),
}


class ExecutionTrace:
    """Capture the actual same-call plan and exception without changing execution."""
    def __init__(self, executor):
        self.executor = executor
        self.plans = []
        self.errors = []

    def execute(self, plan):
        self.plans.append(plan)
        try:
            return self.executor(plan)
        except ConstraintViolation as exc:
            self.errors.append(exc)
            raise


def assert_signed_rejection(outcome, trace, spec, intent):
    assert outcome.status == "reject"
    assert outcome.semantic_request.intent.value == intent
    assert outcome.failure_reason == FailureReason.EVIDENCE_CONSTRAINT_MISMATCH
    assert outcome.policy_result.failure_reason == FailureReason.EVIDENCE_CONSTRAINT_MISMATCH
    assert outcome.rejection_reason == INTERVAL_WARNING
    assert outcome.policy_result.reason == INTERVAL_WARNING
    assert all(getattr(outcome, field) is None for field in (
        "evidence_bundle", "interpretation_input", "interpretation_result",
        "interpretation_digest", "ai_error"))
    assert len(trace.plans) == len(trace.errors) == 1
    error = trace.errors[0]
    assert type(error) is ConstraintViolation
    assert error.reason == FailureReason.EVIDENCE_CONSTRAINT_MISMATCH
    assert str(error) == INTERVAL_WARNING
    plan = trace.plans[0]
    contract = plan.constraint_contract
    assert not plan.unresolved_items
    assert_plan_bindings(plan, contract, resolved=True)
    assert contract.intent == intent and contract.source == "IHME"
    ids = dict(contract.resolved_ids)
    assert ids["cause"] == spec.cause_id
    if spec.fips:
        assert contract.route == ("get_cause_trend", "filter_dataframe")
        assert ids["county"] == spec.fips
        assert contract.value("first_year") == spec.first
        assert contract.value("last_year") == spec.last
    else:
        assert contract.route == ("get_county_ranking",)
        assert "county" not in ids and contract.value("year") == spec.last


def assert_signed_lineage(frame, raw, spec):
    """Require exact reviewed scope and every affected raw warehouse triple."""
    assert len(frame) == spec.rows
    keys = ["fips", "year"]
    assert not frame.duplicated(keys).any()
    assert set(frame.cause_id) == {spec.cause_id}
    assert set(frame.year) == set(range(spec.first, spec.last + 1))
    if spec.fips:
        assert set(frame.fips) == {spec.fips}
    indexed = {}
    for row in raw.itertuples(index=False):
        indexed.setdefault((row.fips, row.year), []).append(row)
    signed = 0
    for row in frame.itertuples(index=False):
        v, lo, hi = map(float, (row.yll_rate, row.lower, row.upper))
        assert all(isfinite(x) for x in (v, lo, hi))
        assert 0 <= v <= hi and lo <= v
        if lo >= 0:
            continue
        signed += 1
        matches = indexed.get((row.fips, row.year), [])
        assert len(matches) == 1, "Missing or duplicate raw lineage"
        original = matches[0]
        assert original.source_file == (
            f"IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_BURDEN_"
            f"{spec.family}_{row.year}_BOTH_Y2026M03D18.CSV")
        assert all(isclose(a, float(b), abs_tol=1e-12, rel_tol=1e-12)
                   for a, b in zip((v, lo, hi), (original.val, original.lower, original.upper)))
    assert signed == spec.signed
    return signed


def verify_signed_warehouse(spec):
    from app.data_access import get_cause_trend, get_county_ranking, run_query
    if spec.fips:
        frame = get_cause_trend(spec.fips, spec.cause_id)
        frame = frame.loc[frame.year.between(spec.first, spec.last)]
    else:
        frame = get_county_ranking(spec.cause_id, spec.last)
    sql = """SELECT fips, year, val, lower, upper, source_file
        FROM ihme.burden WHERE cause_id = ? AND year BETWEEN ? AND ?
        AND sex_name = 'Both' AND race_name = 'Total'
        AND age_name = '20 plus, age standardized'
        AND measure_id = 4 AND metric_id = 3"""
    args = [spec.cause_id, spec.first, spec.last]
    if spec.fips:
        sql += " AND fips = ?"
        args.append(spec.fips)
    return assert_signed_lineage(frame, run_query(sql, args), spec)
