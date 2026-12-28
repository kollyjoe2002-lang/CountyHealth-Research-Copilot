"""Independent numerical lineage audit for fixed samples of existing routes.

No public execution authorization. Queries run against the caller's read-only
connection; raw imported records are not independently authenticated merely
because a route agrees with them.
"""
from collections import defaultdict
from math import isclose, isfinite
import re
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack

import pandas as pd

from ai.coverage_contract import partition_evidence
from ai.scientific_safety import yll_interval_issue, COUNTY_RECORD_WARNING
from ai.provenance_registry import assess_inventory, EXPECTED_INVENTORY_COUNT, EXPECTED_INVENTORY_SHA256
from scripts.utilities.v1_4_source_samples import (
    SPECS, LOCATIONS, VERSION, filename, dataset, matches, location, triple,
    NUMERICAL, MISSING, EXPECTED_COUNTS, validate_reference_values, SampleError,
)


class AuditError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise AuditError(message)


def numeric(value):
    if pd.isna(value):
        return None
    v = float(value)
    need(isfinite(v), "Non-finite estimate")
    return v


def equal(actual, expected, label, tolerance=1e-12):
    a, b = numeric(actual), numeric(expected)
    need((a is None and b is None) or
         (a is not None and b is not None and isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)),
         f"Numerical mismatch: {label}")


def index(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        need(not any(pd.isna(v) for v in key), "Null lineage key")
        need(key not in result, "Duplicate lineage key")
        result[key] = row
    return result


def require_exact(actual, expected, label):
    need(set(actual) == set(expected), f"Scope mismatch: {label}; missing={len(set(expected)-set(actual))}; unexpected={len(set(actual)-set(expected))}")


def source_partition(row, family):
    name = row["source_file"]
    need(isinstance(name, str) and re.fullmatch(r"[A-Z0-9_]+\.CSV", name) is not None,
         "Invalid raw source filename")
    # Source filename does not authenticate content; validate only the observable
    # partition tokens. Do not infer a cause identifier from an unknown token.
    match = re.fullmatch(r"IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_(.+)_(20[01][0-9])_(BOTH|FEMALE|MALE)_(Y[0-9]{4}M[0-9]{2}D[0-9]{2})\.CSV", name)
    need(match is not None, "Unrecognized original source partition")
    token, year, sex, _ = match.groups()
    need(int(year) == int(row["year"]) and sex.title() == row["sex_name"], "Raw source partition identity mismatch")
    need(token.startswith(family+"_") if family in ("BURDEN", "PAF") else token in ("MEAN_BMI","OBESITY","OVERWEIGHT"),
         "Raw source family mismatch")
    return partition_evidence(name).state.value


def check_triple(row, raw, columns=("yll_rate","lower","upper")):
    v, lo, hi = (numeric(raw[k]) for k in ("val","lower","upper"))
    need(v is not None and lo is not None and hi is not None and 0 <= lo <= v <= hi,
         "Invalid raw estimate or interval")
    for col, val in zip(columns, (v, lo, hi)):
        equal(row[col], val, col)


def rank_expected(raw):
    ordered = sorted(raw, key=lambda k: (-raw[k]["val"], k))
    previous, rank, result = None, 0, {}
    for i, key in enumerate(ordered, 1):
        value = raw[key]["val"]
        if i == 1 or value != previous:
            rank = i
        result[key] = (rank, i)
        previous = value
    return result


def records(conn, sql, params=()):
    return conn.execute(sql, list(params)).fetchdf().to_dict("records")


# Independent raw query fixed bases, not a call back into the derived view.
def burden(conn, *, fips=None, cause=None, years=None, dimension=None, group=None):
    bases = {"sex_id":3, "race_id":1, "age_group_id":38}
    if dimension is not None:
        need(dimension in bases and type(group) is int, "Invalid demographic basis")
        bases[dimension] = group
    predicates = ["measure_id=4", "metric_id=3", "measure_name='YLLs (Years of Life Lost)'", "metric_name='Rate'"]
    params = []
    for k, v in bases.items():
        predicates.append(k+"=?"); params.append(v)
    if fips is not None:
        predicates.append("fips=?"); params.append(fips)
    if cause is not None:
        predicates.append("cause_id=?"); params.append(cause)
    if years is not None:
        need(bool(years), "Empty year scope")
        predicates.append("year IN ("+",".join("?" for _ in years)+")"); params.extend(years)
    return records(conn, "SELECT fips, location_id, location_name, cause_id, cause_name, year, sex_name, race_name, age_name, sex_id, race_id, age_group_id, measure_id, metric_id, source_file, val, lower, upper FROM ihme.burden WHERE "+" AND ".join(predicates), params)


def places(conn, *, fips=None, measure="STROKE", years=None, canonical=True):
    sql = """SELECT geoid AS fips, measurement_year, release_year, measure_id,
             carry_forward, source_file, age_adjusted_prevalence AS val,
             age_adjusted_ci_lower AS lower, age_adjusted_ci_upper AS upper
             FROM places.estimates WHERE geography_level='county' AND measure_id=?"""
    params = [measure]
    if fips is not None:
        sql += " AND geoid=?"; params.append(fips)
    if years is not None:
        sql += " AND measurement_year IN ("+",".join("?" for _ in years)+")"; params.extend(years)
    if canonical:
        sql += " AND carry_forward=FALSE"
    return records(conn, sql, params)


def nonnull(rows):
    return [r for r in rows if numeric(r["val"]) is not None]


def exact_source_rows(conn, sql, params):
    # fetchdf converts SQL NULL to NaN for DOUBLE columns; fetchall retains
    # Python None for actual SQL NULL, distinct from a stored IEEE NaN.
    cursor = conn.execute(sql, list(params))
    names = [col[0] for col in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def compare_reference_values(row, ref, spec):
    state = ref.get("observation_state")
    try:
        validate_reference_values(spec, ref["sample_location"], state, ref.get("value"))
    except SampleError as exc:
        raise AuditError(str(exc)) from exc
    if state == MISSING:
        need(all(k in row and row[k] is None for k in ("val","lower","upper")),
             "Missingness mismatch: expected three SQL NULLs, not zero or NaN")
    else:
        try:
            raw = triple(row)
        except SampleError as exc:
            raise AuditError("Invalid warehouse numeric reference") from exc
        for a,b in zip(raw,ref["value"],strict=True):
            equal(a,b,"independently extracted source triple")
    return state


def geographic_key(row):
    key = location(row)
    need(key is not None, "Null geographic lineage key")
    return (int(row["location_id"]), key)


def geographic_index(rows):
    result = {}
    for row in rows:
        key = geographic_key(row)
        need(key not in result, "Duplicate composite geographic lineage key")
        result[key] = row
    return result


def verify_shared_geography(alias, yuma, spec):
    need(geographic_key(alias)==(94063,"04012") and geographic_key(yuma)==(94063,"04027"),
         "Reviewed shared geography identity mismatch")
    need(alias["location_name"]=="La Paz County (Arizona)" and yuma["location_name"]=="Yuma County (Arizona)",
         "Reviewed shared geography name mismatch")
    need(matches(alias,spec) and matches(yuma,spec), "Reviewed shared geography basis mismatch")
    fields = ("source_file","sex_id","sex_name","race_id","race_name","age_group_id","age_name",
              "year","measure_id","measure_name","metric_id","metric_name")
    fields += ("metric",) if dataset(spec)=="BMI" else ("cause_id","cause_name")
    need(all(alias[k]==yuma[k] for k in fields), "Reviewed shared geography partition mismatch")
    try:
        alias_values,yuma_values=triple(alias),triple(yuma)
    except SampleError as exc:
        raise AuditError("Invalid reviewed shared geography estimate") from exc
    for a,b in zip(alias_values,yuma_values,strict=True):
        equal(a,b,"reviewed shared source estimate")


REVIEWED_INTERVAL_IDENTITY = {
    "fips":"55079","location_id":3686,"location_name":"Milwaukee County (Wisconsin)",
    "cause_id":543,"cause_name":"Alzheimer's disease and other dementias",
    "year":2019,"sex_id":3,"sex_name":"Both","race_id":1,"race_name":"Total",
    "age_group_id":38,"age_name":"20 plus, age standardized","measure_id":4,"metric_id":3,
    "source_file":"IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_BURDEN_NEURO_DEMENTIA_2019_BOTH_Y2026M03D18.CSV",
}
REVIEWED_INTERVAL_VALUES = (111.958360949744,-57.0488925808191,271.565334366995)


def reviewed_interval_fidelity(row, raw):
    """Only the independently observed exact cell may pass fidelity, not interpretation."""
    need(all(raw.get(k)==v for k,v in REVIEWED_INTERVAL_IDENTITY.items()),
         "Unreviewed invalid raw estimate or interval")
    for k,v in zip(("val","lower","upper"),REVIEWED_INTERVAL_VALUES,strict=True):
        equal(raw[k],v,"reviewed original signed interval")
    for k,v in zip(("yll_rate","lower","upper"),REVIEWED_INTERVAL_VALUES,strict=True):
        equal(row[k],v,"signed interval presentation fidelity")
    need(yll_interval_issue(pd.DataFrame([row])) is not None, "Signed interval presentation was not withheld")
    return {"scientific_interpretation":"BLOCKED","source_fidelity":"PASS",
            "source_cell":dict(REVIEWED_INTERVAL_IDENTITY),"source_values":list(REVIEWED_INTERVAL_VALUES),
            "evidence":"operator original CSV diagnostic; no independent file digest for this extra observation",
            "presentation":"whole top-causes component withheld; no clipping or removal"}


def source_reference(conn, report):
    need(report.get("sample_version")==VERSION and report.get("status")=="EXTRACTED"
         and report.get("records")==len(SPECS)*len(LOCATIONS), "Reference sample contract mismatch")
    inv = report.get("inventory", {})
    need(inv.get("file_count")==EXPECTED_INVENTORY_COUNT and inv.get("sha256")==EXPECTED_INVENTORY_SHA256
         and inv.get("matches_packet1") is True, "Source reference manifest mismatch")
    inventory_rows = records(conn,"SELECT file_name,file_size_bytes FROM ihme.import_log WHERE status='SUCCESS'")
    actual_inventory = assess_inventory((r["file_name"], int(r["file_size_bytes"])) for r in inventory_rows)
    sizes = {r["file_name"]: int(r["file_size_bytes"]) for r in inventory_rows}
    need(actual_inventory.matches_packet1, "Warehouse inventory does not match Packet 1")
    samples = index(report["samples"], ("source_file",))
    require_exact(samples, {(filename(spec),):None for spec in SPECS}, "predeclared sample files")
    need(all(type(report.get(k)) is int and report[k]==v for k,v in EXPECTED_COUNTS.items()),
         "Reference observation count contract mismatch")
    count = 0
    numeric_count = 0
    missing_cells = []
    for spec in SPECS:
        sample = samples[(filename(spec),)]
        need(re.fullmatch(r"[0-9a-f]{64}",sample["sha256"]) is not None and sample["bytes"]==sizes[filename(spec)] and sample["bytes"]>0,
             "Sample file content digest absent")
        refs = index(sample["records"], ("sample_location",))
        require_exact(refs, {(k,):None for k in LOCATIONS}, "predeclared sample locations")
        expected = list(refs.values())
        d = dataset(spec)
        table = {"BURDEN":"ihme.burden","PAF":"ihme.paf","BMI":"ihme.bmi"}[d]
        fields = "location_id,location_name,fips,sex_id,sex_name,race_id,race_name,age_group_id,age_name,year,measure_id,measure_name,metric_id,metric_name,source_file,val,lower,upper"
        fields += ",metric" if d=="BMI" else ",cause_id,cause_name"
        first = expected[0]
        rows = exact_source_rows(conn, f"SELECT {fields} FROM {table} WHERE source_file=? AND (fips IN (?,?,?,?) OR (location_id=102 AND fips IS NULL)) AND sex_id=? AND race_id=? AND age_group_id=? AND year=? AND measure_id=? AND metric_id=?",
                       [filename(spec),"55079","56001","04027","04012",*[first[k] for k in ("sex_id","race_id","age_group_id","year","measure_id","metric_id")]])
        actual = geographic_index(rows)
        expected_keys = {geographic_key(r) for r in expected}
        need((94063,"04027") in expected_keys, "Reviewed Yuma identity changed")
        require_exact(actual, expected_keys | {(94063,"04012")}, "raw source sample keys plus reviewed alias")
        verify_shared_geography(actual[(94063,"04012")], actual[(94063,"04027")], spec)
        for ref in expected:
            row = actual[geographic_key(ref)]
            # Match every recorded identifier/name, not merely the estimates.
            need(matches(row,spec) and location(row)==ref["sample_location"], "Source sample basis mismatch")
            need(ref["source_file"]==filename(spec) and ref["dataset"]==d and ref["cause_id"]==spec[7] and ref["subtype"]==spec[8], "Reference source identity mismatch")
            for k in ("location_id","location_name","fips","sex_id","sex_name","race_id","race_name","age_group_id","age_name","year","measure_id","measure_name","metric_id","metric_name","source_file"):
                a = None if pd.isna(row[k]) else row[k]
                need(a == ref[k], f"Reference identity mismatch: {k}")
            if d!="BMI":
                need(row["cause_id"]==ref["cause_id"] and row["cause_name"]==ref["cause_name"], "Reference cause mismatch")
            state = compare_reference_values(row, ref, spec)
            if state == NUMERICAL:
                numeric_count += 1
            else:
                missing_cells.append({"source_file": filename(spec), "sample_location": ref["sample_location"],
                    "year": ref["year"], "race_name": ref["race_name"], "cause_name": ref["cause_name"],
                    "observation_state": MISSING, "numerical_estimate_available": False,
                    "missingness_concordance": "PASS"})
            source_partition(row,d)
            count += 1
    counts = {"numerical_records":numeric_count,"missing_records":len(missing_cells),
              "numeric_values":numeric_count*3,"missing_values":len(missing_cells)*3}
    need(counts == EXPECTED_COUNTS and count == len(SPECS)*len(LOCATIONS),
         "Actual observation count mismatch")
    return {"records":count,**counts,"missing_observations":missing_cells,"sample_coverage_only":True,
            "external_authenticity_certified":False,
            "shared_geography": {"additional_records_checked":len(SPECS),
               "county_fips":["04012","04027"],"source_location_id":94063,
               "evidence":"operator original-CSV diagnostic; alias checked against fixed Yuma source reference",
               "interpretation":COUNTY_RECORD_WARNING}}


class RouteAudit:
    def __init__(self, conn, access):
        self.conn, self.access = conn, access
        self.partitions = set()
        self.matched = 0
        self.diagnostics = {}

    def route(self, name, **kwargs):
        fn = getattr(self.access,name)
        frame = fn(**kwargs)
        need(isinstance(frame,pd.DataFrame) and not frame.empty and not frame.columns.duplicated().any(), "Route returned no valid observations")
        return frame.to_dict("records")

    def raw_burden(self, **kwargs):
        return burden(self.conn,**kwargs)

    def match(self,row,raw,cols=("yll_rate","lower","upper"),family="BURDEN"):
        check_triple(row,raw,cols)
        if family!="PLACES":
            self.partitions.add(source_partition(raw,family))
        else:
            need(isinstance(raw["source_file"],str) and bool(raw["source_file"].strip()), "Missing PLACES original filename")
        self.matched += 1

    def current(self, rankable=False):
        sql = "SELECT fips, location_id FROM analytics.vw_current_county_lookup"
        if rankable: sql += " WHERE is_rankable=TRUE"
        return index(records(self.conn,sql),("fips",))

    def county_burden(self, fips, cause=None, years=None):
        rows = self.raw_burden(fips=fips,cause=cause,years=years)
        index(rows,("fips","cause_id","year"))
        rows = nonnull(rows)
        eligible = self.current(rankable=True)
        need((fips,) in eligible,"County is not rankable in warehouse lookup")
        for row in rows:
            need(row["location_id"]==eligible[(fips,)]["location_id"],"County/location identity mismatch")
        return index(rows,("fips","cause_id","year"))

    def snapshot(self,fips,cause,year):
        actual = self.route("get_county_cause_record",fips=fips,cause_id=cause,year=year)
        raw = self.county_burden(fips,cause,[year])
        expected = {(fips,cause,year):None}
        require_exact(raw,expected,"snapshot source")
        out = index(actual,("fips","cause_id","year"))
        require_exact(out,expected,"snapshot result")
        self.match(next(iter(out.values())),next(iter(raw.values())))

    def trend(self,fips,cause):
        out = index(self.route("get_cause_trend",fips=fips,cause_id=cause),("fips","cause_id","year"))
        raw = self.county_burden(fips,cause,range(2000,2020))
        require_exact(out,raw,"warehouse trend")
        need(len(out)>=2,"Trend has fewer than two source years")
        for key,row in out.items(): self.match(row,raw[key])

    def ranking(self,cause,year):
        out = index(self.route("get_county_ranking",cause_id=cause,year=year),("fips",))
        eligible = self.current(rankable=True)
        rows = [r for r in self.raw_burden(cause=cause,years=[year]) if (r["fips"],) in eligible]
        index(rows,("fips",))
        raw = index(nonnull(rows),("fips",))
        require_exact(out,raw,"warehouse ranking universe")
        need(len(raw)>=2,"Ranking requires multiple counties")
        self.diagnostics["geography"] = {"county_records":len(raw), "distinct_ihme_location_ids":len({r["location_id"] for r in raw.values()}), "interpretation":COUNTY_RECORD_WARNING}
        ranks = rank_expected(raw)
        for key,row in out.items():
            need(row["cause_id"]==cause and row["year"]==year and raw[key]["location_id"]==eligible[key]["location_id"],"Ranking identity mismatch")
            self.match(row,raw[key])
            equal(row["national_county_rank"], ranks[key][0], "rank")
            equal(row["national_display_order"], ranks[key][1], "rank display order")
            equal(row["counties_with_estimate"], len(raw), "warehouse ranking denominator")

    def top_causes(self,fips,year):
        out = index(self.route("get_top_causes",fips=fips,year=year,limit=10),("cause_id",))
        eligible = {r["cause_id"] for r in records(self.conn,"SELECT cause_id FROM analytics.dim_cause WHERE include_in_top_cause_ranking=TRUE AND include_in_default_ranking=TRUE")}
        raw = { (r["cause_id"],):r for r in self.county_burden(fips,years=[year]).values() if r["cause_id"] in eligible }
        # Ties at the cutoff are checked by value; do not invent display-label
        # order from raw cause names. Returned causes must all be eligible.
        expected_values = sorted((r["val"] for r in raw.values()),reverse=True)[:10]
        need(len(out)==len(expected_values),"Top cause count mismatch")
        for key,row in out.items():
            need(key in raw and row["fips"]==fips and row["year"]==year,"Unexpected top cause identity")
            if fips=="55079" and year==2019 and key==(543,):
                self.diagnostics["reviewed_interval"] = reviewed_interval_fidelity(row,raw[key])
                self.partitions.add(source_partition(raw[key],"BURDEN"))
                self.matched += 1
            else:
                self.match(row,raw[key])
        if fips=="55079" and year==2019:
            need("reviewed_interval" in self.diagnostics,"Reviewed signed interval missing from fixed top-causes sample")
            from ai.scientific_integration import review_observations
            from ai.constraint_contract import ConstraintViolation
            from types import SimpleNamespace
            try:
                review_observations(SimpleNamespace(source_function="get_top_causes",data=pd.DataFrame(list(out.values())),parameters={}))
            except ConstraintViolation:
                pass
            else:
                raise AuditError("Research report failed to withhold signed interval")
        for a,b in zip(sorted((r["yll_rate"] for r in out.values()),reverse=True),expected_values,strict=True):
            equal(a,b,"top cause selection")

    def long_term(self,fips):
        out = index(self.route("get_long_term_change",fips=fips),("cause_id",))
        eligible = {r["cause_id"] for r in records(self.conn,"SELECT cause_id FROM analytics.dim_cause WHERE include_in_default_ranking=TRUE")}
        raw = { (r["cause_id"],r["year"]):r for r in self.county_burden(fips,years=[2000,2019]).values() if r["cause_id"] in eligible }
        require_exact(out,{(k[0],):None for k in raw},"warehouse endpoint causes")
        for (cause,),row in out.items():
            need(row["fips"]==fips,"Endpoint county mismatch")
            values=[]
            for year in (2000,2019):
                r=raw.get((cause,year))
                val=r["val"] if r else None
                equal(row[f"yll_rate_{year}"],val,"endpoint")
                if r:
                    self.partitions.add(source_partition(r,"BURDEN")); self.matched+=1
                values.append(val)
            a,b=values
            delta=b-a if a is not None and b is not None else None
            equal(row["absolute_change_2000_2019"],delta,"absolute change")
            pct=100*delta/a if delta is not None and a else None
            # Warehouse rounds to two decimals; compare on its documented scale.
            if pct is None: equal(row["percent_change_2000_2019"],None,"percent change")
            else: need(abs(float(row["percent_change_2000_2019"])-pct)<=0.005000000001,"Rounded percent change mismatch")

    def bmi(self,fips,year):
        out=index(self.route("get_bmi_summary",fips=fips,year=year),("metric",))
        raw=index(records(self.conn,"SELECT * FROM ihme.bmi WHERE fips=? AND year=? AND sex_id=3 AND race_id=1 AND age_group_id=38",[fips,year]),("metric",))
        require_exact(out,raw,"BMI source components")
        for key,row in out.items():
            need(row["fips"]==fips and row["year"]==year and row["location_id"]==raw[key]["location_id"],"BMI identity mismatch")
            self.match(row,raw[key],("value","lower","upper"),"BMI")

    def pairs(self,cause,year,dimension,a,b):
        col={"Sex":"sex_id","Race / ethnicity":"race_id","Age group":"age_group_id"}[dimension]
        current=self.current()
        def operand(g):
            rs=[r for r in self.raw_burden(cause=cause,years=[year],dimension=col,group=g) if (r["fips"],) in current]
            index(rs,("fips",))
            result=index(nonnull(rs),("fips",))
            for k,r in result.items():
                need(r["location_id"]==current[k]["location_id"],"Disparity county/location mismatch")
            return result
        return operand(a),operand(b)

    def disparity(self,cause,year,dimension,a,b,measure=None):
        ra,rb=self.pairs(cause,year,dimension,a,b)
        expected=set(ra)&set(rb)
        if measure is None:
            out=index(self.route("get_county_disparity_ranking",cause_id=cause,year=year,dimension=dimension,group_a_id=a,group_b_id=b),("fips",))
            ids=("cause_id","year")
            ca=("group_a_value","group_a_lower","group_a_upper"); cb=("group_b_value","group_b_lower","group_b_upper")
            gap="absolute_gap"
        else:
            pl=index(nonnull(places(self.conn,measure=measure,years=[year])),("fips",))
            expected &= set(pl)
            out=index(self.route("get_places_ihme_demographic_disparity_context",dimension=dimension,group_a_id=a,group_b_id=b,places_measure_id=measure,places_measurement_year=year,ihme_cause_id=cause,ihme_year=year),("fips",))
            ids=("ihme_cause_id","ihme_year")
            ca=("group_a_yll_rate","group_a_yll_lower","group_a_yll_upper"); cb=("group_b_yll_rate","group_b_yll_lower","group_b_yll_upper")
            gap="signed_yll_gap"
        require_exact(out,expected,"warehouse paired scope")
        for k,row in out.items():
            need((row[ids[0]],row[ids[1]],row["group_a_id"],row["group_b_id"])==(cause,year,a,b),"Disparity identity or orientation mismatch")
            self.match(row,ra[k],ca); self.match(row,rb[k],cb)
            delta=ra[k]["val"]-rb[k]["val"]
            equal(row[gap],delta,"signed disparity")
            equal(row["relative_gap_percent"],100*delta/rb[k]["val"] if rb[k]["val"] else None,"relative disparity")
            if measure is not None:
                need(row["places_measure_id"]==measure and row["places_measurement_year"]==year,"PLACES paired identity mismatch")
                self.match(row,pl[k],("places_age_adjusted_prevalence","places_ci_lower","places_ci_upper"),"PLACES")

    def places_trend(self,fips,measure):
        out=index(self.route("get_places_county_measure_trend",fips=fips,measure_id=measure),("measurement_year","release_year"))
        raw=index(places(self.conn,fips=fips,measure=measure,canonical=False),("measurement_year","release_year"))
        require_exact(out,raw,"PLACES warehouse measurement/release years")
        for key,row in out.items():
            r=raw[key]
            need(row["fips"]==fips and row["measure_id"]==measure and row["carry_forward"]==r["carry_forward"],"PLACES trend identity mismatch")
            if numeric(r["val"]) is None:
                for c,k in zip(("age_adjusted_prevalence","age_adjusted_ci_lower","age_adjusted_ci_upper"),("val","lower","upper")): equal(row[c],r[k],c)
            else: self.match(row,r,("age_adjusted_prevalence","age_adjusted_ci_lower","age_adjusted_ci_upper"),"PLACES")

    def cross_trend(self,fips,measure,cause):
        out=index(self.route("get_places_ihme_county_trend_context",fips=fips,places_measure_id=measure,ihme_cause_id=cause),("analysis_year",))
        pl=index(places(self.conn,fips=fips,measure=measure),("measurement_year",))
        ih={(r["year"],):r for r in self.county_burden(fips,cause).values()}
        require_exact(out,set(pl)|set(ih),"cross-source observation years")
        for key,row in out.items():
            need(row["fips"]==fips,"Cross-source county mismatch")
            p,i=pl.get(key),ih.get(key)
            if p is not None:
                need(row["places_measure_id"]==measure and row["places_release_year"]==p["release_year"],"PLACES cross-trend identity mismatch")
                if numeric(p["val"]) is not None: self.match(row,p,("places_age_adjusted_prevalence","places_ci_lower","places_ci_upper"),"PLACES")
                else: equal(row["places_age_adjusted_prevalence"],None,"missing PLACES estimate")
            else: equal(row["places_age_adjusted_prevalence"],None,"absent PLACES year")
            if i is not None:
                need(row["ihme_cause_id"]==cause,"IHME cross-trend cause mismatch")
                self.match(row,i,("ihme_yll_rate","ihme_yll_lower","ihme_yll_upper"))
            else: equal(row["ihme_yll_rate"],None,"absent IHME year")
            p_available=p is not None and numeric(p["val"]) is not None
            need(bool(row["places_available"])==p_available and bool(row["ihme_available"])==(i is not None)
                 and bool(row["same_year_overlap"])==(p_available and i is not None),"Cross-source availability mismatch")

    def rurality(self,measure,cause,year):
        out=index(self.route("get_places_ihme_rurality_comparison",places_measure_id=measure,places_measurement_year=year,ihme_cause_id=cause,ihme_year=year),("rurality_group",))
        pl=index(nonnull(places(self.conn,measure=measure,years=[year])),("fips",))
        ih=index([r for r in nonnull(self.raw_burden(cause=cause,years=[year])) if r["fips"] is not None and (r["fips"],) in pl],("fips",))
        rucc=index(records(self.conn,"SELECT fips,rucc_code,source_year FROM geography.rucc_2023"),("fips",))
        groups=defaultdict(list)
        for key in set(pl)&set(ih)&set(rucc):
            r=rucc[key]
            need(r["source_year"]==2023,"RUCC source vintage mismatch")
            code=r["rucc_code"]
            label="Metro" if code in (1,2,3) else "Nonmetro adjacent" if code in (4,6,8) else "Nonmetro not adjacent" if code in (5,7,9) else None
            if label is None: continue
            need(isinstance(pl[key]["source_file"],str) and bool(pl[key]["source_file"].strip()),"Missing PLACES source filename")
            self.partitions.add(source_partition(ih[key],"BURDEN"))
            groups[(label,)].append((pl[key]["val"],ih[key]["val"]))
            self.matched+=2
        require_exact(out,groups,"warehouse RUCC groups")
        need(len(groups)==3,"Expected all three RUCC groups in this case")
        for key,row in out.items():
            need((row["places_measure_id"],row["places_measurement_year"],row["ihme_cause_id"],row["ihme_year"],row["rucc_source_year"])==(measure,year,cause,year,2023),"Rurality identity mismatch")
            values=groups[key]
            equal(row["counties"],len(values),"RUCC county count")
            for i,source in enumerate(("places_prevalence","ihme_yll_rate")):
                equal(row["mean_"+source],mean(v[i] for v in values),"RUCC unweighted mean")
                equal(row["median_"+source],median(v[i] for v in values),"RUCC median")


def run_case_matrix(conn):
    from app import data_access
    # Every actual route invocation, including nested cached helpers, uses the
    # same explicit read-only connection. No production path or cache reuse.
    with ExitStack() as stack:
        stack.enter_context(patch.object(data_access,"run_query",lambda sql,parameters=None: conn.execute(sql,list(parameters or ())).fetchdf()))
        for name in dir(data_access):
            if name.startswith("get_"):
                fn=getattr(data_access,name)
                if hasattr(fn,"__wrapped__"):
                    stack.enter_context(patch.object(data_access,name,fn.__wrapped__))
        a=RouteAudit(conn,data_access)
        cases=[
            ("snapshot",lambda:a.snapshot("55079",493,2019)),
            ("trend",lambda:a.trend("55079",493)),
            ("national_ranking",lambda:a.ranking(493,2019)),
            ("profile_top_causes",lambda:a.top_causes("55079",2019)),
            ("profile_long_term",lambda:a.long_term("55079")),
            ("profile_bmi",lambda:a.bmi("55079",2019)),
            ("sex_disparity",lambda:a.disparity(493,2019,"Sex",1,2)),
            ("places_history",lambda:a.places_trend("55079","CHD")),
            ("cross_source_history",lambda:a.cross_trend("55079","CHD",493)),
            ("cross_source_sex_disparity",lambda:a.disparity(493,2019,"Sex",1,2,"CHD")),
            ("cross_source_rurality",lambda:a.rurality("CHD",493,2019)),
        ]
        def demographic(dimension,field,labels):
            groups=records(conn,f"SELECT DISTINCT {field}_id AS id,{field}_name AS name FROM ihme.burden WHERE cause_id=493 AND year=2019" if field=="race"
                           else "SELECT DISTINCT age_group_id AS id,age_name AS name FROM ihme.burden WHERE cause_id=493 AND year=2019")
            mapping=index(groups,("name",))
            need(all((label,) in mapping for label in labels),"Required sample demographic label unavailable")
            a.disparity(493,2019,dimension,*[int(mapping[(label,)]["id"]) for label in labels])
        cases.extend([("race_disparity",lambda:demographic("Race / ethnicity","race",("Non-Latino, Black","Non-Latino, White"))),
                      ("age_disparity",lambda:demographic("Age group","age",("60 to 64","80 to 84")))])
        results=[]
        for name,fn in cases:
            a.matched=0; a.partitions=set(); a.diagnostics={}; tick=perf_counter()
            try:
                fn()
                need(a.matched>0,"No original source records compared")
                status,reason="PASS","Sample warehouse numerical lineage and declared scope matched"
            except Exception as exc:
                status,reason="FAIL",str(exc) if isinstance(exc,AuditError) else type(exc).__name__
            results.append(dict(case=name,status=status,reason=reason,matched_records=a.matched,
                                source_partition_states=sorted(a.partitions),diagnostics=a.diagnostics,seconds=round(perf_counter()-tick,3)))
        return results

def profile_interval_scope(conn):
    """Count actual top-ten route rows (not independent source locations)."""
    rows = records(conn, """
        WITH ranked AS (
            SELECT r.fips, r.year, r.cause_id, r.yll_rate, r.lower, r.upper,
                   ROW_NUMBER() OVER (PARTITION BY r.fips, r.year
                       ORDER BY r.yll_rate DESC, r.cause_name, r.cause_id) AS pos
            FROM analytics.vw_county_rankings_display r
            JOIN analytics.dim_cause c ON r.cause_id=c.cause_id
            WHERE c.include_in_top_cause_ranking=TRUE
        ), profile AS (
            SELECT fips, year, COUNT(*) AS rows,
                   COUNT(*) FILTER (WHERE yll_rate IS NULL OR lower IS NULL OR upper IS NULL
                        OR NOT isfinite(yll_rate) OR NOT isfinite(lower) OR NOT isfinite(upper)
                        OR yll_rate < 0 OR lower > yll_rate OR upper < yll_rate) AS other_invalid,
                   COUNT(*) FILTER (WHERE isfinite(yll_rate) AND isfinite(lower) AND isfinite(upper)
                        AND lower < 0 AND yll_rate >= 0 AND lower <= yll_rate AND yll_rate <= upper) AS signed
            FROM ranked WHERE pos<=10 GROUP BY fips, year
        )
        SELECT year, COUNT(*) AS returned_county_profiles,
            SUM(rows)::BIGINT AS top_cause_rows,
            COUNT(*) FILTER (WHERE signed>0) AS profiles_with_signed_bounds,
            COUNT(*) FILTER (WHERE other_invalid>0) AS profiles_with_other_invalid_bounds,
            COUNT(*) FILTER (WHERE signed>0 AND other_invalid=0) AS profiles_eligible_for_bmi_check
        FROM profile GROUP BY year ORDER BY year
    """)
    need(bool(rows), "No profile scope observations")
    return {"status":"PASS", "coverage":"returned county-year top-ten routes, not independent source locations or external universe",
            "annual_counts":rows}
