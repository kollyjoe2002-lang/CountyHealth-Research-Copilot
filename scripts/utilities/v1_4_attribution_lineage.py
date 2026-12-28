"""Fixed original-source extraction and independent isolated read-only audit.

Run extract on the original CSV machine, then audit against an isolated
warehouse. Never write to the warehouse, activate capabilities, or release.
"""
from contextlib import ExitStack
from dataclasses import asdict
import argparse
import csv
import json
from math import isclose
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai.attribution_lineage import Cell, LineageError, VERSION, assess_pair, compare_cell, validate_cell, same_number
from ai.provenance_registry import Dataset, SourceObservation, RawEstimate, assess_inventory
from ai.uncertainty_contract import IntervalState
from scripts.utilities.qualification_contract import candidate_identity, runtime_identity, source_fingerprint
from scripts.utilities.v1_4_source_samples import integer, location
from scripts.utilities.v1_4_lineage_audit import exact_source_rows, rank_expected
from scripts.utilities.run_v1_4_scientific_qualification import validate_paths, connect_isolated

PARENT = "84497a86ce5d99d2face781646b4971d6cb26922"
PREFIX = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"
LOCATIONS = {
    "USA": (102, "United States of America"),
    "55079": (3686, "Milwaukee County (Wisconsin)"),
    "56001": (None, "Albany County (Wyoming)"),
    "04012": (94063, "La Paz County (Arizona)"),
    "04027": (94063, "Yuma County (Arizona)"),
}
CAUSES = {
    "CVD_IHD": (493, "Ischemic heart disease"),
    "DIABETES": (587, "Diabetes mellitus"),
    "NEO_COLORECTAL": (441, "Colon and rectum cancer"),
    "NEURO_DEMENTIA": (543, "Alzheimer's disease and other dementias"),
}
# Exact predeclared pairs: three 2019 causes, IHD historical control,
# IHD sex controls, and the reviewed signed dementia cell. No substitution.
DESIGN = (
    ("CVD_IHD", 2019, "Both", tuple(LOCATIONS)),
    ("DIABETES", 2019, "Both", tuple(LOCATIONS)),
    ("NEO_COLORECTAL", 2019, "Both", tuple(LOCATIONS)),
    ("CVD_IHD", 2000, "Both", tuple(LOCATIONS)),
    ("CVD_IHD", 2019, "Female", ("55079",)),
    ("CVD_IHD", 2019, "Male", ("55079",)),
    ("NEURO_DEMENTIA", 2019, "Both", ("55079",)),
)
INT_FIELDS = ("location_id","sex_id","race_id","age_group_id","cause_id","year","measure_id","metric_id")
TEXT_FIELDS = ("location_name","sex_name","race_name","age_name","cause_name","measure_name","metric_name")
FIELDS = (*INT_FIELDS, *TEXT_FIELDS, "fips", "source_file", "val", "lower", "upper")


def need(test, message):
    if not test:
        raise LineageError(message)


def filename(d, family, year, sex):
    return f"{PREFIX}{d.value}_{family}_{year}_{sex.upper()}_Y2026M03D18.CSV"


def file_design():
    return {filename(d, family, year, sex): (d, family, year, sex, locs)
            for family, year, sex, locs in DESIGN for d in (Dataset.BURDEN, Dataset.PAF)}


def raw_values(row, *, csv_input=False):
    vals = tuple(row[k] for k in ("val","lower","upper"))
    if csv_input:
        if all(v == "" for v in vals):
            return RawEstimate(None, None, None)
        need(all(isinstance(v, str) and bool(v.strip()) for v in vals), "INCOMPLETE_OR_MALFORMED_CSV_TRIPLE")
        try:
            vals = tuple(float(v) for v in vals)
        except (ValueError, TypeError) as exc:
            raise LineageError("MALFORMED_CSV_TRIPLE") from exc
    else:
        need(all(v is None or type(v) in (int, float) for v in vals), "INVALID_NUMERIC_TYPE")
    return RawEstimate(*vals)


def row_cell(row, d, *, csv_input=False):
    if csv_input:
        ints = {k: integer(row[k]) for k in INT_FIELDS}
        fips = location(row)
        need(fips is not None, "SOURCE_LOCATION_REQUIRED")
        fips = None if fips == "USA" else fips
    else:
        ints = {k: row[k] for k in INT_FIELDS}
        need(all(type(v) is int for v in ints.values()), "INVALID_SOURCE_IDENTIFIER")
        fips = row["fips"]
    s = SourceObservation(row["source_file"], d, ints["year"], row["sex_name"], row["race_name"],
                          ints["age_group_id"], row["age_name"], ints["measure_id"], row["measure_name"],
                          ints["metric_id"], row["metric_name"], cause_id=ints["cause_id"], cause_name=row["cause_name"])
    cell = Cell(fips, ints["location_id"], row["location_name"], ints["sex_id"], ints["race_id"], s,
                raw_values(row, csv_input=csv_input))
    validate_cell(cell)
    return cell


def cell_record(cell):
    s = cell.source
    return {**{k: getattr(cell, k) for k in ("fips","location_id","location_name","sex_id","race_id")},
            **{k: getattr(s,k) for k in ("source_file","cause_id","cause_name","year","sex_name","race_name","age_group_id","age_name","measure_id","measure_name","metric_id","metric_name")},
            "val":cell.raw.value,"lower":cell.raw.lower,"upper":cell.raw.upper}


def assert_spec(cell, spec, key):
    d, family, year, sex, locs = spec
    s = cell.source
    need(key in locs and (cell.fips or "USA") == key, "SAMPLE_SCOPE_MISMATCH")
    i, name = LOCATIONS[key]
    need((i is None or cell.location_id == i) and cell.location_name == name, "SAMPLE_GEOGRAPHY_MISMATCH")
    need((s.dataset,s.source_file,s.year,s.sex_name,s.cause_id,s.cause_name) ==
         (d,filename(d,family,year,sex),year,sex,*CAUSES[family]), "SAMPLE_PARTITION_MISMATCH")


def extract_file(path, spec):
    d, family, year, sex, locs = spec
    need(path.name == filename(d,family,year,sex), "FILENAME_MISMATCH")
    before = source_fingerprint(path)
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(FIELDS)-{"source_file"}
        need(reader.fieldnames is not None and len(set(reader.fieldnames)) == len(reader.fieldnames)
             and required <= set(reader.fieldnames), "CSV_SCHEMA_MISMATCH")
        for row in reader:
            key = location(row)
            if key not in locs:
                continue
            # Select exact identifiers. Validate labels, measure, version and
            # all values after selection; don't filter away conflicting rows.
            if (integer(row["year"]),integer(row["sex_id"]),integer(row["race_id"]),integer(row["age_group_id"]),integer(row["cause_id"])) != (
                    year,{"Both":3,"Female":2,"Male":1}[sex],1,38,CAUSES[family][0]):
                continue
            need(None not in row and all(row[k] is not None for k in required), "MALFORMED_CSV_ROW")
            cell = row_cell({**row,"source_file":path.name},d,csv_input=True)
            assert_spec(cell,spec,key)
            need(key not in result,"DUPLICATE_SOURCE_CELL")
            result[key] = cell_record(cell)
    need(set(result)==set(locs),"MISSING_FIXED_SOURCE_CELL")
    need(source_fingerprint(path)==before,"ORIGINAL_FILE_CHANGED")
    return {"source_file":path.name,"sha256":before["sha256"],"bytes":before["bytes"],
            "records":[result[k] for k in locs]}


def inventory_files(source):
    files = {}
    for p in source.rglob("*"):
        if p.is_symlink() and p.suffix.upper()==".CSV":
            raise LineageError("SYMLINK_SOURCE_FILE")
        if p.is_file() and p.suffix.upper()==".CSV":
            need(p.name not in files,"DUPLICATE_SOURCE_FILENAME")
            files[p.name]=p
    return files


def extract(source):
    files=inventory_files(source)
    inv=assess_inventory((name,p.stat().st_size) for name,p in files.items())
    need(inv.matches_packet1,"SOURCE_INVENTORY_MISMATCH")
    samples=[extract_file(files[name],spec) for name,spec in file_design().items()]
    after=inventory_files(source)
    need(assess_inventory((name,p.stat().st_size) for name,p in after.items())==inv,"SOURCE_INVENTORY_CHANGED")
    report={"version":VERSION,"inventory":asdict(inv),"samples":samples,
            "external_source_authenticity_certified":False}
    validate_reference(report)
    return report


def validate_reference(report):
    need(report.get("version")==VERSION and report.get("external_source_authenticity_certified") is False,
         "REFERENCE_VERSION_OR_AUTHORIZATION_MISMATCH")
    from ai.provenance_registry import EXPECTED_INVENTORY_COUNT, EXPECTED_INVENTORY_SHA256
    need(report.get("inventory")=={"file_count":EXPECTED_INVENTORY_COUNT,"sha256":EXPECTED_INVENTORY_SHA256,
                                "matches_packet1":True},"REFERENCE_INVENTORY_MISMATCH")
    samples={}
    design=file_design()
    for sample in report["samples"]:
        name=sample["source_file"]
        need(name in design and name not in samples and type(sample["bytes"]) is int and sample["bytes"]>0
             and isinstance(sample["sha256"],str) and re.fullmatch(r"[0-9a-f]{64}",sample["sha256"]),
             "REFERENCE_FILE_IDENTITY_MISMATCH")
        spec=design[name]
        cells={}
        for raw in sample["records"]:
            need(set(raw)==set(FIELDS),"REFERENCE_CELL_SCHEMA_MISMATCH")
            cell=row_cell(raw,spec[0]); key=cell.fips or "USA"; assert_spec(cell,spec,key)
            need(key not in cells,"DUPLICATE_REFERENCE_CELL")
            cells[key]=cell
        need(set(cells)==set(spec[4]),"REFERENCE_CELL_SCOPE_MISMATCH")
        samples[name]=(sample,cells)
    need(set(samples)==set(design),"REFERENCE_FILE_SCOPE_MISMATCH")
    geographic_ids={}
    for _,cells in samples.values():
        for key,cell in cells.items():
            need(key not in geographic_ids or geographic_ids[key]==cell.location_id,"SAMPLE_GEOGRAPHY_CHANGED_ACROSS_PARTITIONS")
            geographic_ids[key]=cell.location_id
    need(len(set(geographic_ids.values()))==len(geographic_ids)-1,"UNEXPECTED_SHARED_SAMPLE_GEOGRAPHY")
    # Preserve the already reviewed Milwaukee signed BURDEN cell. PAF is
    # extracted independently; do not estimate it from BURDEN.
    from scripts.utilities.v1_4_lineage_audit import REVIEWED_INTERVAL_VALUES
    reviewed=samples[filename(Dataset.BURDEN,"NEURO_DEMENTIA",2019,"Both")][1]["55079"].raw
    need(all(isclose(a,b,rel_tol=1e-12,abs_tol=1e-12) for a,b in zip(
        (reviewed.value,reviewed.lower,reviewed.upper),REVIEWED_INTERVAL_VALUES,strict=True)),
        "PREVIOUSLY_REVIEWED_SIGNED_CELL_CHANGED")
    pairs=[]
    for family,year,sex,locs in DESIGN:
        a=samples[filename(Dataset.BURDEN,family,year,sex)][1]
        b=samples[filename(Dataset.PAF,family,year,sex)][1]
        for key in locs:
            pairs.append(assess_pair(a[key],b[key]))
        if "04012" in locs:
            for cells in (a,b):
                x,y=cells["04012"],cells["04027"]
                need(x.location_id==y.location_id and x.source==y.source and x.raw==y.raw,
                     "SHARED_SOURCE_ESTIMATE_MISMATCH")
    return samples,pairs


def warehouse_cell(conn, cell):
    s=cell.source
    table={Dataset.BURDEN:"ihme.burden",Dataset.PAF:"ihme.paf"}[s.dataset]
    # No filter on source filename or measure/metric: competing rows cannot
    # disappear behind the expected filename. SQL NULL remains Python None.
    geo="fips IS NULL AND location_id=?" if cell.fips is None else "fips=?"
    raw=exact_source_rows(conn,f"SELECT {','.join(FIELDS)} FROM {table} WHERE {geo} AND cause_id=? AND year=? AND sex_id=? AND race_id=? AND age_group_id=?",
        [cell.location_id if cell.fips is None else cell.fips,s.cause_id,s.year,cell.sex_id,cell.race_id,s.age_group_id])
    need(len(raw)==1,"WAREHOUSE_CELL_MISSING_OR_DUPLICATE")
    actual=row_cell(raw[0],s.dataset)
    compare_cell(actual,cell)
    return actual


def warehouse_reference(conn, report):
    samples,pairs=validate_reference(report)
    rows=exact_source_rows(conn,"SELECT file_name,file_size_bytes FROM ihme.import_log WHERE status='SUCCESS'",[])
    inv=assess_inventory((r["file_name"],r["file_size_bytes"]) for r in rows)
    need(inv.matches_packet1,"WAREHOUSE_INVENTORY_MISMATCH")
    sizes={r["file_name"]:r["file_size_bytes"] for r in rows}
    lookup={}
    for name,(sample,cells) in samples.items():
        need(sizes.get(name)==sample["bytes"],"WAREHOUSE_IMPORT_SIZE_MISMATCH")
        lookup[name]={k:warehouse_cell(conn,v) for k,v in cells.items()}
    paired=[]
    for family,year,sex,locs in DESIGN:
        a=lookup[filename(Dataset.BURDEN,family,year,sex)]
        b=lookup[filename(Dataset.PAF,family,year,sex)]
        for key in locs:
            result=assess_pair(a[key],b[key])
            paired.append({"location":key,"location_id":result.location_id,"cause_id":a[key].source.cause_id,
                           "year":year,"sex":sex,"burden_state":result.burden.state.value,"paf_state":result.paf.state.value,
                           "burden_includes_zero":result.burden.includes_zero,"paf_includes_zero":result.paf.includes_zero})
    return lookup,{"status":"PASS","source_records":2*len(pairs),"paired_cells":len(pairs),
                   "source_file_count":len(samples),"pair_diagnostics":paired,
                   "file_hashes":{name:sample["sha256"] for name,(sample,_) in samples.items()},
                   "warehouse_file_contents_authenticated":False,"total_burden_derived":False}


def match_route_row(row, cell, *, projected=False):
    s=cell.source
    need((row["fips"],row["cause_id"],row["year"],row["cause_name"])==
         (cell.fips,s.cause_id,s.year,s.cause_name),"ROUTE_CELL_IDENTITY_MISMATCH")
    if "location_id" in row:
        need(row["location_id"]==cell.location_id,"ROUTE_LOCATION_IDENTITY_MISMATCH")
    for name,val in zip(("yll_rate","lower","upper"),(cell.raw.value,cell.raw.lower,cell.raw.upper),strict=True):
        need(same_number(row[name],val),
             "ROUTE_TRIPLE_MISMATCH")
    if projected:
        record=cell_record(cell)
        record["value"]=record["val"]
        for k in ("source_file","location_id","cause_name","sex_name","race_name","age_group_id",
                  "age_name","measure_id","measure_name","metric_id","metric_name","value","lower","upper"):
            name="scientific_"+k
            need(name in row,"ROUTE_PROJECTION_MISSING")
            if k in ("value","lower","upper"):
                need(same_number(row[name],record[k]),"ROUTE_PROJECTED_TRIPLE_MISMATCH")
            else:
                need(row[name]==record[k],"ROUTE_PROJECTED_IDENTITY_MISMATCH")


def rank_diagnostics(conn, route, reference_cells):
    """Verify county-record rank, not a ranking of independent source units."""
    sql=f"SELECT {','.join(FIELDS)} FROM ihme.burden WHERE cause_id=493 AND year=2019 AND sex_id=3 AND race_id=1 AND age_group_id=38"
    raw=exact_source_rows(conn,sql,[])
    eligible=exact_source_rows(conn,"SELECT fips,location_id FROM analytics.vw_current_county_lookup WHERE is_rankable=TRUE",[])
    keys={r["fips"]:r["location_id"] for r in eligible}
    need(len(keys)==len(eligible),"DUPLICATE_RANKABLE_COUNTY_KEY")
    cells={}
    seen=set()
    for record in raw:
        k=record["fips"]
        if k not in keys: continue
        need(k not in seen,"DUPLICATE_RANK_SOURCE_CELL")
        seen.add(k)
        cell=row_cell(record,Dataset.BURDEN)
        need(cell.location_id==keys[k] and cell.source.source_file==filename(Dataset.BURDEN,"CVD_IHD",2019,"Both"),
             "RANK_SOURCE_IDENTITY_MISMATCH")
        if validate_cell(cell).state is not IntervalState.MISSING: cells[k]=cell
    result={}
    for row in route:
        k=row["fips"]
        need(k not in result and k in cells,"RANK_SCOPE_MISMATCH")
        match_route_row(row,cells[k]); result[k]=row
    need(set(result)==set(cells) and len(cells)>1,"RANK_SCOPE_MISMATCH")
    expected=rank_expected({k:{"val":c.raw.value} for k,c in cells.items()})
    for k,row in result.items():
        need((row["national_county_rank"],row["national_display_order"],row["counties_with_estimate"])==
             (*expected[k],len(cells)),"RANK_OR_DENOMINATOR_MISMATCH")
    groups={}
    for k,c in cells.items(): groups.setdefault(c.location_id,[]).append(k)
    for key,c in reference_cells.items():
        if key=="USA": continue
        need(key in cells,"REFERENCE_COUNTY_NOT_IN_RANK")
        compare_cell(cells[key],c)
    shared=[sorted(ks) for ks in groups.values() if len(ks)>1]
    need(any({"04012","04027"}<=set(ks) for ks in shared),"REVIEWED_SHARED_GEOGRAPHY_NOT_IN_RANK")
    unequal=[ks for ks in shared if len({cells[k].raw for k in ks})!=1]
    need(not unequal,"SHARED_RANK_LOCATION_ESTIMATES_DIFFER")
    return {"county_records":len(cells),"distinct_ihme_location_ids":len(groups),
            "shared_location_groups":len(shared),"shared_groups":sorted(shared),
            "eligible_warehouse_counties":len(keys),"warehouse_counties_without_numeric_estimate":len(keys)-len(cells),
            "rank_basis":"county records; competition rank; ties retain distinct FIPS display order",
            "independent_estimation_units_certified":False,"external_geographic_universe_certified":False}


def route_audit(conn, lookup):
    from app import data_access
    with ExitStack() as stack:
        stack.enter_context(patch.object(data_access,"run_query",lambda sql,parameters=None: conn.execute(sql,list(parameters or ())).fetchdf()))
        for name in ("get_county_cause_record","get_cause_trend","get_county_ranking"):
            fn=getattr(data_access,name)
            if hasattr(fn,"__wrapped__"): stack.enter_context(patch.object(data_access,name,fn.__wrapped__))
        count=0
        for name,cells in lookup.items():
            spec=file_design()[name]
            if spec[0]!=Dataset.BURDEN or spec[3]!="Both": continue
            for key,cell in cells.items():
                if key=="USA": continue
                rows=data_access.get_county_cause_record(fips=key,cause_id=cell.source.cause_id,year=cell.source.year).to_dict("records")
                need(len(rows)==1,"SNAPSHOT_PROJECTION_MISSING_OR_DUPLICATE")
                match_route_row(rows[0],cell,projected=True); count+=1
        trend=data_access.get_cause_trend(fips="55079",cause_id=493).to_dict("records")
        for year in (2000,2019):
            rows=[r for r in trend if r["year"]==year]
            need(len(rows)==1,"TREND_SAMPLE_MISSING_OR_DUPLICATE")
            match_route_row(rows[0],lookup[filename(Dataset.BURDEN,"CVD_IHD",year,"Both")]["55079"])
        ranking=data_access.get_county_ranking(cause_id=493,year=2019).to_dict("records")
        geo=rank_diagnostics(conn,ranking,lookup[filename(Dataset.BURDEN,"CVD_IHD",2019,"Both")])
    return {"status":"PASS","snapshot_projected_cells":count,"trend_sample_endpoints":2,"ranking":geo,
            "signed_interval_presentation_authorized":False}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    e=sub.add_parser("extract"); e.add_argument("--source-dir",required=True,type=Path); e.add_argument("--output",required=True,type=Path)
    a=sub.add_parser("audit")
    for field in ("warehouse","source-reference","output"): a.add_argument("--"+field,required=True,type=Path)
    for field in ("candidate-sha","warehouse-sha256","source-reference-sha256"): a.add_argument("--"+field,required=True)
    a.add_argument("--confirm-isolated",action="store_true",required=True)
    args=p.parse_args()
    if args.mode=="extract":
        need(args.source_dir.is_dir() and not args.output.exists() and not args.output.is_symlink()
             and not args.output.resolve().is_relative_to(args.source_dir.resolve()),"UNSAFE_EXTRACTION_PATH")
        result=extract(args.source_dir)
        with args.output.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False)
        print("FIXED ORIGINAL SOURCE EXTRACTION: PASS; no warehouse concordance yet")
        print("Reference SHA256:",source_fingerprint(args.output)["sha256"])
        return 0
    w,r,o=validate_paths(args.warehouse,args.source_reference,args.output)
    identity=candidate_identity(ROOT,args.candidate_sha); runtime=runtime_identity(ROOT)
    need(identity["status"]==runtime["status"]=="PASS" and subprocess.run(
        ["git","merge-base","--is-ancestor",PARENT,args.candidate_sha],cwd=ROOT,capture_output=True).returncode==0,
        "CANDIDATE_OR_RUNTIME_UNVERIFIED")
    before={"warehouse":source_fingerprint(w),"reference":source_fingerprint(r)}
    need(before["warehouse"]["sha256"]==args.warehouse_sha256 and before["reference"]["sha256"]==args.source_reference_sha256,
         "EXPLICIT_INPUT_DIGEST_MISMATCH")
    os.umask(0o077)
    result={"candidate":identity,"runtime":runtime,"input_before":before,
            "release_authorized":False,"presentation_authorized":False,"multidimensional_activation":False,
            "external_source_authenticity_certified":False}
    try:
        with tempfile.TemporaryDirectory(prefix="epicounty-attribution-") as temp:
            with connect_isolated(w,temp) as conn:
                lookup,result["source_concordance"]=warehouse_reference(conn,json.loads(r.read_text(encoding="utf-8")))
                result["route_lineage"]=route_audit(conn,lookup)
    except Exception as exc:
        result["audit_error"]=str(exc) if isinstance(exc,LineageError) else type(exc).__name__
    try:
        result["inputs_unchanged"]=before=={"warehouse":source_fingerprint(w),"reference":source_fingerprint(r)} and not Path(str(w)+".wal").exists()
        result["candidate_unchanged"]=candidate_identity(ROOT,args.candidate_sha)==identity
    except Exception:
        result["inputs_unchanged"]=result["candidate_unchanged"]=False
    ok=(result.get("source_concordance",{}).get("status")=="PASS" and result.get("route_lineage",{}).get("status")=="PASS"
        and result["inputs_unchanged"] and result["candidate_unchanged"] and "audit_error" not in result)
    result["classification"]="SAMPLED ATTRIBUTION LINEAGE CONCORDANCE PASSED; NOT RELEASE QUALIFIED" if ok else "ATTRIBUTION LINEAGE AUDIT FAILED; NOT RELEASE QUALIFIED"
    with o.open("x",encoding="utf-8") as f: json.dump(result,f,indent=2,allow_nan=False)
    print(result["classification"])
    if not ok: print("Audit error:",result.get("audit_error","input or candidate integrity"))
    return 0 if ok else 1


if __name__=="__main__":
    raise SystemExit(main())
