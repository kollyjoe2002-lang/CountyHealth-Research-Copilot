"""No credentials, real warehouse or activation. Synthetic fixture regressions."""
from dataclasses import replace
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ai.attribution_lineage import LineageError, assess_pair, compare_cell, validate_cell, same_number
from ai.provenance_registry import Dataset, RawEstimate, EXPECTED_INVENTORY_COUNT, EXPECTED_INVENTORY_SHA256
from ai.uncertainty_contract import IntervalState
from scripts.utilities.v1_4_attribution_lineage import (
    FIELDS, DESIGN, LOCATIONS, CAUSES, file_design, filename, row_cell, validate_reference,
    extract_file, warehouse_cell, match_route_row, rank_diagnostics, route_audit, warehouse_reference, VERSION,
)
from scripts.utilities.v1_4_lineage_audit import REVIEWED_INTERVAL_VALUES


def fixture(d, family="CVD_IHD", year=2019, sex="Both", key="55079"):
    loc,name=LOCATIONS[key]; cause,cn=CAUSES[family]
    value=(10.,8.,12.) if d==Dataset.BURDEN else (.2,.1,.3)
    if family=="NEURO_DEMENTIA":
        value=REVIEWED_INTERVAL_VALUES if d==Dataset.BURDEN else (.1,-.05,.25)
    return dict(fips=None if key=="USA" else key,location_id=loc or 555,
                location_name=name,sex_id={"Male":1,"Female":2,"Both":3}[sex],sex_name=sex,
                race_id=1,race_name="Total",age_group_id=38,age_name="20 plus, age standardized",
                cause_id=cause,cause_name=cn,year=year,measure_id=4,
                measure_name="YLLs (Years of Life Lost)",metric_id=3 if d==Dataset.BURDEN else 2,
                metric_name="Rate" if d==Dataset.BURDEN else "Percent",
                source_file=filename(d,family,year,sex),**dict(zip(("val","lower","upper"),value)))


def reference():
    return {"version":VERSION,"external_source_authenticity_certified":False,
            "inventory":{"file_count":EXPECTED_INVENTORY_COUNT,"sha256":EXPECTED_INVENTORY_SHA256,"matches_packet1":True},
            "samples":[{"source_file":name,"sha256":"a"*64,"bytes":100,
                        "records":[fixture(d,family,year,sex,k) for k in locs]}
                       for name,(d,family,year,sex,locs) in file_design().items()]}


def output(raw, projected=False):
    result={k:raw[k] for k in ("fips","cause_id","cause_name","year","location_id","lower","upper")}
    result["yll_rate"]=raw["val"]
    if projected:
        for k in ("source_file","location_id","cause_name","sex_name","race_name","age_group_id","age_name",
                  "measure_id","measure_name","metric_id","metric_name","lower","upper"):
            result["scientific_"+k]=raw[k]
        result["scientific_value"]=raw["val"]
    return result


class Contract(unittest.TestCase):
    def cell(self,d=Dataset.BURDEN,**kwargs):
        return row_cell(fixture(d,**kwargs),d)

    def test_design_exact_counts_and_pairing(self):
        samples,pairs=validate_reference(reference())
        self.assertEqual((len(samples),len(pairs)),(14,23))
        self.assertEqual(sum(len(v[1]) for v in samples.values()),46)
        self.assertTrue(all(not (p.authorizes_execution or p.authorizes_presentation or p.authenticates_source) for p in pairs))

    def test_pair_identity_and_orientation(self):
        a,b=self.cell(),self.cell(Dataset.PAF)
        assess_pair(a,b)
        for other in (self.cell(Dataset.PAF,year=2000),self.cell(Dataset.PAF,key="04027"),
                      self.cell(Dataset.PAF,sex="Female"),self.cell(Dataset.PAF,family="DIABETES"),a):
            with self.subTest(other=other),self.assertRaises(LineageError): assess_pair(a,other)
        with self.assertRaises(LineageError): assess_pair(b,a)

    def test_shared_id_not_same_county(self):
        a=self.cell(key="04012")
        b=self.cell(Dataset.PAF,key="04027")
        self.assertEqual(a.location_id,b.location_id)
        with self.assertRaises(LineageError): assess_pair(a,b)

    def test_measure_label_and_release(self):
        raw=fixture(Dataset.BURDEN)
        for delta in ({"metric_id":2},{"metric_name":"Percent"},{"measure_id":5},{"measure_name":"Prevalence"},
                      {"source_file":raw["source_file"].replace("Y2026M03D18","Y2026M01D06")},
                      {"cause_name":"Stroke"},{"cause_id":494},{"sex_id":1},{"race_id":2},{"age_group_id":17}):
            with self.subTest(delta=delta),self.assertRaises(LineageError): row_cell({**raw,**delta},Dataset.BURDEN)

    def test_malformed_numerics_and_missing(self):
        a,b=self.cell(),self.cell(Dataset.PAF)
        vacant=replace(a,raw=RawEstimate(None,None,None))
        self.assertIs(validate_cell(vacant).state,IntervalState.MISSING)
        with self.assertRaises(LineageError): assess_pair(vacant,b)
        for values in ((None,0,None),(float("nan"),0,1),(float("inf"),0,1),(-1,-2,0),(1,-1,2),(True,0,1)):
            with self.subTest(values=values),self.assertRaises(LineageError):
                validate_cell(replace(a,raw=RawEstimate(*values)))
        with self.assertRaises(LineageError): compare_cell(vacant,replace(a,raw=RawEstimate(0,0,0)))
        with self.assertRaises(LineageError): validate_cell(replace(b,raw=RawEstimate(.2,.1,1.1)))

    def test_zero_is_not_a_rounding_substitute(self):
        self.assertFalse(same_number(1e-15,0.0))
        self.assertFalse(same_number(float("nan"),float("nan")))
        self.assertTrue(same_number(1.,1.+1e-14))
        a=self.cell(); z=replace(a,raw=RawEstimate(1.,0.,2.)); t=replace(a,raw=RawEstimate(1.,1e-15,2.))
        with self.assertRaises(LineageError): compare_cell(z,t)

    def test_signed_dementia_pair_no_transform(self):
        a,b=self.cell(family="NEURO_DEMENTIA"),self.cell(Dataset.PAF,family="NEURO_DEMENTIA")
        p=assess_pair(a,b)
        self.assertEqual(p.burden.raw,a.raw)
        self.assertEqual(p.paf.raw,b.raw)
        self.assertTrue(p.burden.includes_zero and p.paf.includes_zero)
        self.assertFalse(p.authorizes_presentation)

    def test_reference_scope_and_alias_mutation(self):
        for mutation in ("missing_file","missing_cell","duplicate","alias_triple","alias_id","other_location","changed_signed","forged_auth"):
            r=reference(); a=r["samples"][0]
            if mutation=="missing_file": r["samples"].pop()
            elif mutation=="missing_cell": a["records"].pop()
            elif mutation=="duplicate": a["records"].append(a["records"][0].copy())
            elif mutation=="alias_triple": a["records"][-1]["val"]=11
            elif mutation=="alias_id": a["records"][-1]["location_id"]=1234
            elif mutation=="other_location": a["records"][2]["location_id"]=999
            elif mutation=="changed_signed": r["samples"][-2]["records"][0]["val"]=112.
            elif mutation=="forged_auth": r["external_source_authenticity_certified"]=True
            with self.subTest(mutation=mutation),self.assertRaises(LineageError): validate_reference(r)

    def test_exact_source_extraction_and_duplicate(self):
        name,spec=next(iter(file_design().items()))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/name
            rows=[fixture(*spec[:4],key=k) for k in spec[4]]
            def write(rs):
                with path.open("w",newline="",encoding="utf-8") as f:
                    writer=csv.DictWriter(f,fieldnames=[k for k in FIELDS if k!="source_file"],extrasaction="ignore")
                    writer.writeheader();writer.writerows(rs)
            write(rows)
            sample=extract_file(path,spec)
            self.assertEqual(len(sample["records"]),5)
            self.assertEqual(len(sample["sha256"]),64)
            write([*rows,rows[-1]])
            with self.assertRaises(LineageError): extract_file(path,spec)
            write(rows[:-1])
            with self.assertRaises(LineageError): extract_file(path,spec)

    def test_route_projection_tampering(self):
        raw=fixture(Dataset.BURDEN); cell=row_cell(raw,Dataset.BURDEN)
        row=output(raw,True)
        match_route_row(row,cell,projected=True)
        for k,v in (("fips","04027"),("scientific_source_file","unverified.csv"),("scientific_metric_id",2),
                    ("scientific_lower",9.),("yll_rate",11.),("cause_id",587),("year",2000)):
            with self.subTest(k=k),self.assertRaises(LineageError):
                match_route_row({**row,k:v},cell,projected=True)
        row.pop("scientific_measure_name")
        with self.assertRaises(LineageError): match_route_row(row,cell,projected=True)

    def test_rank_exact_county_record_scope(self):
        raw=[fixture(Dataset.BURDEN,key=k) for k in ("04012","04027","55079","56001")]
        cells={r["fips"]:row_cell(r,Dataset.BURDEN) for r in raw}
        route=[{**output(r),"national_county_rank":1,"national_display_order":i+1,"counties_with_estimate":4}
               for i,r in enumerate(raw)]
        def query(conn,sql,params):
            return raw if "ihme.burden" in sql else [{"fips":r["fips"],"location_id":r["location_id"]} for r in raw]
        with patch("scripts.utilities.v1_4_attribution_lineage.exact_source_rows",side_effect=query):
            result=rank_diagnostics(None,route,cells)
            self.assertEqual((result["county_records"],result["distinct_ihme_location_ids"]),(4,3))
            self.assertFalse(result["external_geographic_universe_certified"])
            for bad in (route[:-1],[*route,route[0]], [{**route[0],"counties_with_estimate":3},*route[1:]]):
                with self.assertRaises(LineageError): rank_diagnostics(None,bad,cells)
            raw[1]["val"]=11.
            altered=[dict(r) for r in route]
            altered[1]["yll_rate"]=11.
            altered[1]["national_display_order"]=1
            altered[0]["national_display_order"]=2
            for i in (0,2,3): altered[i]["national_county_rank"]=2
            with self.assertRaises(LineageError): rank_diagnostics(None,altered,{})


class SQLFixture(unittest.TestCase):
    def test_full_fixture_source_and_actual_routes(self):
        import duckdb
        from types import SimpleNamespace
        ref=reference()
        with duckdb.connect(":memory:") as conn:
            conn.execute("CREATE SCHEMA ihme")
            conn.execute("CREATE SCHEMA analytics")
            cols=",".join(k+(" BIGINT" if k.endswith("_id") or k=="year" else " DOUBLE" if k in ("val","lower","upper") else " VARCHAR") for k in FIELDS)
            for d in ("burden","paf"):
                conn.execute(f"CREATE TABLE ihme.{d} ({cols})")
            conn.execute("CREATE TABLE ihme.import_log(file_name VARCHAR,file_size_bytes BIGINT,status VARCHAR)")
            for sample in ref["samples"]:
                name=sample["source_file"]; d=file_design()[name][0].value.lower()
                conn.execute("INSERT INTO ihme.import_log VALUES (?,?,?)",[name,sample["bytes"],"SUCCESS"])
                for raw in sample["records"]:
                    conn.execute(f"INSERT INTO ihme.{d} VALUES ("+",".join("?" for _ in FIELDS)+")",[raw[k] for k in FIELDS])
            # Synthetic materialized route views; exercise existing data-access
            # wrappers and their raw projection against real in-memory SQL.
            conn.execute("""CREATE VIEW analytics.vw_current_county_lookup AS
                SELECT DISTINCT fips,location_id,TRUE AS is_rankable FROM ihme.burden WHERE fips IS NOT NULL""")
            conn.execute("""CREATE VIEW analytics.vw_county_rankings_display AS
                SELECT location_id,location_name,fips,year,cause_id,cause_name,val AS yll_rate,lower,upper,
                    1 AS county_cause_rank,
                    RANK() OVER(PARTITION BY cause_id,year ORDER BY val DESC) AS national_county_rank,
                    ROW_NUMBER() OVER(PARTITION BY cause_id,year ORDER BY val DESC,fips) AS national_display_order,
                    COUNT(*) OVER(PARTITION BY cause_id,year) AS counties_with_estimate,
                    100.0 AS burden_percentile
                FROM ihme.burden WHERE fips IS NOT NULL AND sex_id=3""")
            conn.execute("""CREATE VIEW analytics.vw_current_county_cause_rankings AS
                SELECT * FROM analytics.vw_county_rankings_display""")
            # Only the predeclared 14 fixture files exist; isolate this one
            # inventory prerequisite from the independently exercised SQL.
            with patch("scripts.utilities.v1_4_attribution_lineage.assess_inventory",return_value=SimpleNamespace(matches_packet1=True)):
                lookup,concordance=warehouse_reference(conn,ref)
                self.assertEqual(concordance["paired_cells"],23)
                result=route_audit(conn,lookup)
                self.assertEqual(result["snapshot_projected_cells"],17)
                self.assertEqual(result["trend_sample_endpoints"],2)
                self.assertEqual(result["ranking"]["distinct_ihme_location_ids"],3)
                self.assertFalse(result["signed_interval_presentation_authorized"])
                conn.execute("UPDATE ihme.paf SET lower=0 WHERE cause_id=543")
                with self.assertRaises(LineageError): warehouse_reference(conn,ref)

    def test_independent_warehouse_cell_sql_and_duplicates(self):
        import duckdb
        with duckdb.connect(":memory:") as conn:
            conn.execute("CREATE SCHEMA ihme")
            conn.execute("CREATE TABLE ihme.burden ("+",".join(k+(" BIGINT" if k.endswith("_id") or k=="year" else " DOUBLE" if k in ("val","lower","upper") else " VARCHAR") for k in FIELDS)+")")
            raw=fixture(Dataset.BURDEN)
            cell=row_cell(raw,Dataset.BURDEN)
            insert="INSERT INTO ihme.burden VALUES ("+",".join("?" for _ in FIELDS)+")"
            conn.execute(insert,[raw[k] for k in FIELDS])
            self.assertEqual(warehouse_cell(conn,cell),cell)
            conn.execute("UPDATE ihme.burden SET lower=9")
            with self.assertRaises(LineageError): warehouse_cell(conn,cell)
            conn.execute("UPDATE ihme.burden SET lower=8")
            conn.execute(insert,[raw[k] if k!="source_file" else "WRONG.CSV" for k in FIELDS])
            with self.assertRaises(LineageError): warehouse_cell(conn,cell)


if __name__=="__main__": unittest.main(verbosity=2)
