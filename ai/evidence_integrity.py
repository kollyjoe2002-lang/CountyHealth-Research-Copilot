"""Packet 2: independent evidence identity checks and immutable execution receipt.

A receipt detects accidental mutation and request/result substitution, not a
cryptographic attestation of the warehouse or scientific validity. Only
projected row identities are observed; SQL-enforced population bases remain
certified route properties, not independently observed demographics.
"""
from dataclasses import dataclass, replace
import re
from hashlib import sha256
import json
import pandas as pd

from ai.constraint_contract import ConstraintViolation, assert_plan_bindings, _FILTER_OPERATIONS
from ai.conversation_contracts import FailureReason as R


def stop(detail):
    raise ConstraintViolation(R.EVIDENCE_CONSTRAINT_MISMATCH, detail)


def require_values(frame, expected):
    if not isinstance(frame, pd.DataFrame):
        stop("Evidence is not a dataframe.")
    for column, value in expected.items():
        if column not in frame or frame[column].isna().any() or not frame[column].eq(value).all():
            stop(f"Returned evidence does not match the bound {column}.")


def unique(frame, columns):
    if not set(columns) <= set(frame) or frame[list(columns)].isna().any().any() or frame.duplicated(list(columns)).any():
        stop("Returned observation keys are missing or duplicated.")


def range_values(frame, column, params):
    if column not in frame or not frame[column].between(params["first_year"], params["last_year"]).all():
        stop("Returned years fall outside the executed interval.")


def _inspect_identity(item):
    f, p, df = item.source_function, item.parameters, item.data
    if not isinstance(df, pd.DataFrame) or df.columns.duplicated().any():
        stop("Invalid evidence table.")
    if df.empty:
        raise ConstraintViolation(R.DATA_UNAVAILABLE, "Required analytical evidence has no rows.")
    expected = {}
    keys = ()
    if f in {"get_bmi_summary", "get_top_causes", "get_long_term_change", "get_county_cause_record", "get_cause_trend"}:
        expected["fips"] = p["fips"]
        if "year" in p: expected["year"] = p["year"]
        if "cause_id" in p: expected["cause_id"] = p["cause_id"]
        keys = {"get_bmi_summary": ("fips", "year", "metric"), "get_top_causes": ("cause_id",),
                "get_long_term_change": ("cause_id",), "get_county_cause_record": ("fips", "year", "cause_id"),
                "get_cause_trend": ("year",)}[f]
        if f == "get_cause_trend": range_values(df, "year", p)
        if f == "get_top_causes" and len(df) > p["limit"]: stop("Profile ranking exceeds its limit.")
    elif f == "get_places_county_measure_trend":
        expected = {"fips": p["fips"], "measure_id": p["measure_id"], "measurement_year": p["measurement_year"], "carry_forward": False}
        keys = ("fips", "measurement_year")
    elif f == "get_county_ranking":
        expected = {k: p[k] for k in ("cause_id", "year")}
        keys = ("fips",)
    elif f == "get_county_disparity_ranking":
        expected = {k: p[k] for k in ("cause_id", "year", "group_a_id", "group_b_id")}
        keys = ("fips",)
    elif f in {"get_places_ihme_demographic_disparity_context", "get_places_ihme_rurality_comparison"}:
        expected = {k: p[k] for k in ("ihme_cause_id", "ihme_year", "places_measure_id", "places_measurement_year")}
        if f.endswith("disparity_context"):
            expected.update({k: p[k] for k in ("group_a_id", "group_b_id")})
            expected["ihme_dimension"] = p["dimension"]
            keys = ("fips",)
        else:
            expected["rucc_source_year"] = 2023
            keys = ("rurality_group",)
            if not set(df.get("rurality_group", ())) <= {"Metro", "Nonmetro adjacent", "Nonmetro not adjacent"}:
                stop("Unexpected rurality group.")
    elif f == "get_places_ihme_county_trend_context":
        expected = {"fips": p["fips"]}
        keys = ("analysis_year",)
        range_values(df, "analysis_year", p)
        flags = []
        for source, column, param, value_col in (
                ("places", "places_measure_id", "places_measure_id", "places_age_adjusted_prevalence"),
                ("ihme", "ihme_cause_id", "ihme_cause_id", "ihme_yll_rate")):
            flag = source + "_available"
            if not {flag, column, value_col} <= set(df) or df[flag].isna().any() or not df[flag].eq(df[value_col].notna()).all():
                stop("Cross-source availability metadata is inconsistent.")
            # Non-null identities must match even where numeric values are missing.
            require_values(df.loc[df[column].notna()], {column: p[param]})
            require_values(df.loc[df[flag]], {column: p[param]})
            if not df[flag].any():
                raise ConstraintViolation(R.DATA_UNAVAILABLE, "One requested source has no observations in the interval.")
            flags.append(df[flag])
        if "same_year_overlap" not in df or df["same_year_overlap"].isna().any() or not df["same_year_overlap"].eq(flags[0] & flags[1]).all():
            stop("Cross-source overlap metadata is inconsistent.")
    else:
        stop("No evidence identity verifier for this route.")
    require_values(df, expected)
    unique(df, keys)
    if "fips" in df and (not df["fips"].astype(str).str.fullmatch(r"[0-9]{5}").all() or df["fips"].astype(str).str.endswith("000").any()):
        stop("Evidence includes an invalid county identifier.")
    # Required measure columns must be present; no all-null estimate may be
    # presented as a successful numerical analysis. Missing individual values
    # remain visible rather than being imputed.
    value_columns = {
        "get_bmi_summary": ("value",), "get_top_causes": ("yll_rate",),
        "get_long_term_change": ("yll_rate_2000","yll_rate_2019"),
        "get_county_cause_record": ("yll_rate",), "get_cause_trend": ("yll_rate",),
        "get_places_county_measure_trend": ("age_adjusted_prevalence",),
        "get_county_ranking": ("yll_rate",),
        "get_county_disparity_ranking": ("group_a_value", "group_b_value"),
        "get_places_ihme_demographic_disparity_context": ("group_a_yll_rate","group_b_yll_rate","places_age_adjusted_prevalence"),
        "get_places_ihme_rurality_comparison": ("mean_places_prevalence","mean_ihme_yll_rate"),
        "get_places_ihme_county_trend_context": ("places_age_adjusted_prevalence","ihme_yll_rate"),
    }[f]
    import numpy as np
    for col in value_columns:
        if col not in df: stop("Required estimate column is missing.")
        numeric = pd.to_numeric(df[col], errors="coerce")
        if (df[col].notna() & ~np.isfinite(numeric)).any():
            stop("Evidence contains a non-finite or invalid estimate.")
        if not numeric.notna().any():
            raise ConstraintViolation(R.DATA_UNAVAILABLE, "Required estimate is absent.")
    observed = {k: str(v) for k,v in expected.items()}
    observed["returned_rows"] = str(len(df))
    if "rurality_group" in df: observed["rurality_groups"] = ", ".join(sorted(df["rurality_group"].unique()))
    for col in ("year", "measurement_year", "analysis_year", "ihme_year", "places_measurement_year"):
        if col in df:
            observed[col] = ", ".join(map(str, sorted(df[col].dropna().unique())))
    if f == "get_places_ihme_county_trend_context":
        for source, col in (("places", "places_measure_id"), ("ihme", "ihme_cause_id")):
            observed[col] = str(p[col])
            observed[source+"_observed_years"] = ", ".join(map(str, sorted(df.loc[df[source+"_available"], "analysis_year"].unique())))
    return observed


def inspect_item(item):
    if getattr(item, "withheld", None) is not None:
        stop("Withheld evidence requires a verified partial-profile contract.")
    observed = _inspect_identity(item)
    from ai.scientific_integration import review_observations
    observed.update(review_observations(item))
    return tuple(sorted(observed.items()))


_PROFILE = ("get_bmi_summary", "get_top_causes", "get_long_term_change")


def prepare_profile(plan, bundle):
    """Withhold whole dependent components, only for the exact profile route."""
    from ai.models import WithheldComponent
    from ai.scientific_safety import yll_interval_issue, bmi_interval_issue, LONG_TERM_WITHHELD, PARTIAL_PROFILE
    if plan.constraint_contract.intent != "county_profile":
        return
    if tuple(i.source_function for i in bundle.items) != _PROFILE:
        stop("Unexpected profile route.")
    if [(i.source_function, i.parameters) for i in bundle.items] != _expected_items(plan):
        stop("Profile route parameters differ from executed plan.")
    if any(i.withheld is not None for i in bundle.items):
        stop("Unexpected pre-existing withholding.")
    bmi, top, change = bundle.items
    issue = yll_interval_issue(top.data)
    if not issue:
        return
    # Only an actual finite ordered negative lower bound qualifies for partial
    # presentation. Missing bounds, malformed rows and other violations fail closed.
    import math
    if not {"yll_rate", "lower", "upper"} <= set(top.data):
        stop(issue)
    negative = False
    for v, lo, hi in top.data[["yll_rate", "lower", "upper"]].itertuples(index=False, name=None):
        try:
            if any(isinstance(x, (bool, str)) for x in (v, lo, hi)) or not all(math.isfinite(x) for x in (v, lo, hi)) or not lo <= v <= hi or v < 0:
                stop(issue)
            negative |= lo < 0
        except (TypeError, ValueError, OverflowError):
            stop(issue)
    if not negative:
        stop(issue)
    identities = [_inspect_identity(i) for i in bundle.items]
    if bmi_interval_issue(bmi.data):
        stop(bmi_interval_issue(bmi.data))
    inspect_item(bmi)
    for index, reason in ((1, issue), (2, LONG_TERM_WITHHELD)):
        item = bundle.items[index]
        digest = sha256(_canonical((list(item.data.columns), list(map(str,item.data.dtypes)),
                        pd.util.hash_pandas_object(item.data,index=True).tolist())).encode()).hexdigest()
        marker = WithheldComponent(reason, len(item.data), digest, tuple(sorted(identities[index].items())))
        bundle.items[index] = replace(item, data=pd.DataFrame(), interpretation_note="", withheld=marker)
    bundle.warnings.append(PARTIAL_PROFILE)


def is_partial(bundle):
    return any(i.withheld is not None for i in bundle.items)


def _inspect_bundle(bundle, contract):
    from ai.attribution_contract import route_basis
    expected = route_basis(contract.intent, contract.source)
    if contract.value("measure_basis") != expected or bundle.context.get("measure_basis") != expected:
        stop("Evidence measure basis differs from the certified route.")
    if not is_partial(bundle):
        return tuple((i.source_function, inspect_item(i)) for i in bundle.items)
    from ai.models import WithheldComponent
    from ai.scientific_safety import INTERVAL_WARNING, LONG_TERM_WITHHELD, PARTIAL_PROFILE, bmi_interval_issue
    if (contract.intent != "county_profile" or tuple(i.source_function for i in bundle.items) != _PROFILE
            or tuple(contract.route) != _PROFILE or PARTIAL_PROFILE not in bundle.warnings):
        stop("Partial evidence is outside its approved route.")
    bmi, top, change = bundle.items
    if bmi.withheld is not None or bmi_interval_issue(bmi.data):
        stop("Partial profile has no qualified independent BMI component.")
    result = [(bmi.source_function, inspect_item(bmi))]
    for item, reason in ((top, INTERVAL_WARNING), (change, LONG_TERM_WITHHELD)):
        marker = item.withheld
        if (not isinstance(marker, WithheldComponent) or marker.reason != reason
                or not isinstance(item.data, pd.DataFrame) or item.data.shape != (0, 0)
                or marker.rows < 1 or not re.fullmatch(r"[0-9a-f]{64}", marker.digest)):
            stop("Invalid withheld component.")
        identity = dict(marker.identity)
        if (identity.get("fips") != str(item.parameters["fips"])
                or identity.get("returned_rows") != str(marker.rows)
                or ("year" in item.parameters and identity.get("year") != str(item.parameters["year"]))):
            stop("Withheld component identity differs from route.")
        result.append((item.source_function, tuple(sorted({**identity, "presentation": "WITHHELD",
            "reason": reason, "raw_digest": marker.digest}.items()))))
    return tuple(result)


def _canonical(value):
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":"))


def fingerprint(bundle):
    h = sha256()
    h.update(_canonical((bundle.question.raw_text, bundle.intent.value, bundle.context, bundle.warnings)).encode())
    for item in bundle.items:
        df = item.data
        h.update(_canonical((item.source_function, item.parameters, item.title, item.evidence_type,
                             item.interpretation_note, item.withheld, list(df.columns), list(map(str, df.dtypes)),
                             list(df.index.names), str(df.index.dtype))).encode())
        h.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class EvidenceReceipt:
    contract: object
    requested: str
    amended_request: str
    executed: tuple[tuple[str, str], ...]
    observations: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    digest: str

    @property
    def title(self):
        values = dict(self.executed)
        return ("Partial — " if values.get("Completeness") == "PARTIAL" else "") + " | ".join(v for v in (values["Operation"], values["Source"], values.get("County", values.get("County FIPS")),
                                     values.get("Cause", values.get("Cause ID")), values.get("Measure", values.get("Measure ID")),
                                     values.get("Group A"), values.get("Group B"), values.get("Period")) if v)

    def lines(self):
        return tuple(f"{k}: {v}" for k,v in self.executed) + tuple(
            f"{fn} — " + ("withheld " if dict(values).get("presentation") == "WITHHELD" else "observed ") + "; ".join(f"{k}={v}" for k,v in values)
            for fn, values in self.observations)


def _expected_items(plan):
    items = []
    for step in plan.steps:
        if step.function_name in _FILTER_OPERATIONS:
            fn, p = items[-1]
            items[-1] = (fn, {**p, **step.parameters})
        elif step.function_name in plan.constraint_contract.route:
            items.append((step.function_name, dict(step.parameters)))
    return items


def issue_receipt(plan, bundle):
    c = plan.constraint_contract
    assert_plan_bindings(plan, c, resolved=True)
    if bundle.intent != plan.intent or bundle.question != plan.question or bundle.context != plan.resolved_context:
        stop("Bundle identity differs from executed plan.")
    if [(i.source_function, i.parameters) for i in bundle.items] != _expected_items(plan):
        stop("Returned evidence route or parameters differ from executed plan.")
    observations = _inspect_bundle(bundle, c)
    ids = dict(c.resolved_ids)
    for key, name in (("year", "year"), ("measurement_year", "year"), ("ihme_year", "year"),
                      ("places_measurement_year", "year"), ("first_year", "first_year"),
                      ("last_year", "last_year"), ("dimension", "dimension")):
        if key in bundle.context and c.value(name) is not None and bundle.context[key] != c.value(name):
            stop("Context labels disagree with the executed constraint.")
    period = str(c.value("year")) if c.value("year") is not None else f"{c.value('first_year')}–{c.value('last_year')}"
    operation = ("County observations by source and measurement year"
                 if c.intent == "trend_comparison" and c.source == "PLACES_IHME"
                 else c.intent.replace("_", " ").title())
    from ai.attribution_contract import basis_label
    executed = [("Operation", operation), ("Source", c.source), ("Period", period),
                ("Route methodology (not result certification)", basis_label(c.value("measure_basis")))]
    if c.source in ("IHME", "PLACES_IHME"):
        from ai.scientific_presentation import VERSION, SAMPLE_SCOPE, AUDIT_CANDIDATE, AUDIT_SHA256
        executed.extend((("Scientific presentation contract", VERSION),
                         ("Historical sampled qualification (not current result certification)", SAMPLE_SCOPE),
                         ("Historical audit candidate", AUDIT_CANDIDATE),
                         ("Historical audit report SHA256", AUDIT_SHA256)))
    if is_partial(bundle): executed.append(("Completeness", "PARTIAL"))
    for id_name, label in (("county","County FIPS"), ("cause","Cause ID"), ("measure","Measure ID"),
                           ("group_a","Group A ID"), ("group_b","Group B ID")):
        if id_name in ids: executed.append((label, str(ids[id_name])))
    for id_name, label, key in (("county", "County", "location_name"), ("cause", "Cause", "cause_name"),
                                 ("measure", "Measure", "places_measure_name"),
                                 ("group_a", "Group A", "group_a_name"), ("group_b", "Group B", "group_b_name")):
        if id_name in ids and dict(c.resolved_labels).get(key): executed.append((label, str(dict(c.resolved_labels)[key])))
    # Where the source actually projects names, cross-check them too.
    for item in bundle.items:
        for col, key, id_name in (("cause_name", "cause_name", "cause"), ("ihme_cause_name", "cause_name", "cause"),
                                  ("group_a", "group_a_name", "group_a"), ("group_b", "group_b_name", "group_b"),
                                  ("measure_name", "places_measure_name", "measure"), ("places_measure_name", "places_measure_name", "measure")):
            if id_name in ids and col in item.data and bundle.context.get(key):
                require_values(item.data.loc[item.data[col].notna()], {col: bundle.context[key]})
    for name in ("geography", "dimension", "direction"):
        if c.value(name): executed.append((name.title(), str(c.value(name))))
    for constraint in c.constraints:
        if constraint.origin == "fixed":
            executed.append(("Certified route basis (not row-observed)", f"{constraint.name}: {constraint.canonical}"))
    if c.original_question:
        executed.append(("Confirmed amended request", bundle.question.raw_text))
    for change in c.changes:
        executed.append(("Confirmed request change", change))
    executed = tuple(executed)
    digest = sha256(_canonical((fingerprint(bundle), c, executed, observations)).encode()).hexdigest()
    return EvidenceReceipt(c, c.original_question or bundle.question.raw_text, bundle.question.raw_text, executed, observations, digest)


def verify_receipt(bundle, plan=None, *, required=False):
    receipt = bundle.receipt
    if receipt is None:
        if required or bundle.receipt_required or is_partial(bundle): stop("Required evidence receipt is absent.")
        return
    if not isinstance(receipt, EvidenceReceipt):
        stop("Invalid evidence receipt.")
    if plan is not None:
        if receipt != issue_receipt(plan, bundle):
            stop("Evidence receipt does not match the executed plan.")
    elif receipt.digest != sha256(_canonical((fingerprint(bundle), receipt.contract, receipt.executed, receipt.observations)).encode()).hexdigest() or receipt.amended_request != bundle.question.raw_text or receipt.requested != (receipt.contract.original_question or bundle.question.raw_text) or receipt.contract.intent != bundle.intent.value:
        stop("Evidence changed after verification.")
    if receipt.observations != _inspect_bundle(bundle, receipt.contract):
        stop("Returned observations changed after verification.")

def interpretation_digest(bundle, interpretation_input, result):
    """Bind the validated narrative and its exact input to the evidence receipt."""
    from dataclasses import asdict
    verify_receipt(bundle, required=True)
    return sha256(_canonical((bundle.receipt.digest, asdict(interpretation_input), asdict(result))).encode()).hexdigest()
