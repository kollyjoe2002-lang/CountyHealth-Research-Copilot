"""Credential-free tests of source extraction and numerical qualification logic."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import pandas as pd
from scripts.utilities.v1_4_source_samples import (
    SPECS,LOCATIONS,VERSION,dataset,filename,extract_file,SampleError,location,
    MISSING_SPEC,MISSING_LOCATION,NUMERICAL,MISSING,EXPECTED_COUNTS,source_values,expected_state,
)
from scripts.utilities.v1_4_lineage_audit import (
    AuditError,RouteAudit,index,equal,require_exact,rank_expected,source_partition,check_triple,source_reference,compare_reference_values,exact_source_rows,geographic_index,verify_shared_geography,reviewed_interval_fidelity,REVIEWED_INTERVAL_IDENTITY,REVIEWED_INTERVAL_VALUES,
)
from scripts.utilities.run_v1_4_scientific_qualification import validate_paths, connect_isolated

FILENAME=filename(SPECS[1])


class PureChecks(unittest.TestCase):
    def test_fixed_sample_design(self):
        self.assertEqual(len(SPECS)*len(LOCATIONS),48)
        self.assertEqual(len({filename(s) for s in SPECS}),12)
        self.assertGreater(len({s[1] for s in SPECS}),1)
        self.assertEqual({s[2] for s in SPECS},{"BOTH","FEMALE","MALE"})
        self.assertGreater(len({s[3] for s in SPECS}),1)
        self.assertGreater(len({s[4] for s in SPECS}),1)

    def fixture(self,path,extra=False,missing=False):
        rows=[]
        for i,key in enumerate(LOCATIONS):
            rows.append(dict(location_id=102 if key=="USA" else i+1000,
                             location_name=key,fips="" if key=="USA" else str(int(key))+".0",
                             sex_id=3,sex_name="Both",race_id=1,race_name="Total",
                             age_group_id=38,age_name="20 plus, age standardized",year=2019,
                             measure_id=4,measure_name="YLLs (Years of Life Lost)",metric_id=3,metric_name="Rate",
                             cause_id=493,cause_name="Ischemic heart disease",val=10+i,lower=8+i,upper=12+i))
        if extra: rows.append(rows[0].copy())
        if missing: rows.pop()
        with path.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def test_extract_uses_exact_source_keys(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/FILENAME
            self.fixture(path)
            result=extract_file(path,SPECS[1])
            self.assertEqual([r["sample_location"] for r in result["records"]],list(LOCATIONS))
            self.assertEqual(result["records"][3]["fips"],"04027")
            self.assertEqual(result["records"][3]["value"],[13,11,15])
            self.assertEqual(len(result["sha256"]),64)

    def test_extraction_rejects_duplicate_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/FILENAME
            for kwargs in ({"extra":True},{"missing":True}):
                self.fixture(p,**kwargs)
                with self.assertRaises(SampleError): extract_file(p,SPECS[1])

    def test_missing_source_only_at_reviewed_exact_cell(self):
        blank=dict(val="", lower="", upper="")
        self.assertEqual(source_values(blank,MISSING_SPEC,MISSING_LOCATION),(MISSING,[None]*3))
        for spec,key in ((SPECS[1],MISSING_LOCATION),(MISSING_SPEC,"55079")):
            with self.assertRaises(SampleError): source_values(blank,spec,key)

    def test_missing_csv_cell_rejects_partial_malformed_or_changed(self):
        for values in (("","",None),("","0",""),(" ","",""),("NaN","NaN","NaN"),("1","0","2"),("bad","","")):
            with self.subTest(values=values), self.assertRaises(SampleError):
                source_values(dict(zip(("val","lower","upper"),values)),MISSING_SPEC,MISSING_LOCATION)
        for values in (("1","","2"),("bad","0","2"),("NaN","0","2"),("1","2","0")):
            with self.subTest(values=values), self.assertRaises(SampleError):
                source_values(dict(zip(("val","lower","upper"),values)),SPECS[1],"USA")

    def test_extractor_preserves_entire_missing_observation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/filename(MISSING_SPEC)
            self.fixture(p)
            with p.open(newline="") as f:
                rows=list(csv.DictReader(f))
            for row,key in zip(rows,LOCATIONS,strict=True):
                row.update(cause_id=587,cause_name="Diabetes mellitus",race_name="Non-Latino, Black",race_id=2)
                if key==MISSING_LOCATION: row.update(val="",lower="",upper="")
            with p.open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader();writer.writerows(rows)
            refs=extract_file(p,MISSING_SPEC)["records"]
            self.assertEqual(refs[2]["sample_location"],MISSING_LOCATION)
            self.assertEqual(refs[2]["observation_state"],MISSING)
            self.assertEqual(refs[2]["value"],[None]*3)
            self.assertTrue(all(r["observation_state"]==NUMERICAL for i,r in enumerate(refs) if i!=2))

    def test_missing_warehouse_rejects_zero_nan_partial_and_missing_column(self):
        ref=dict(sample_location=MISSING_LOCATION,observation_state=MISSING,value=[None]*3)
        self.assertEqual(compare_reference_values(dict(val=None,lower=None,upper=None),ref,MISSING_SPEC),MISSING)
        for raw in (dict(val=0,lower=0,upper=0),dict(val=None,lower=None,upper=0),
                    dict(val=float("nan"),lower=None,upper=None),dict(val=None,lower=None)):
            with self.subTest(raw=raw),self.assertRaises(AuditError):
                compare_reference_values(raw,ref,MISSING_SPEC)

    def test_ref_schema_rejects_reclassification_and_non_numeric_values(self):
        raw=dict(val=10,lower=9,upper=11)
        for state,values in ((MISSING,[None]*3),(NUMERICAL,[True,0,1]),
                             (NUMERICAL,["10",9,11]),(NUMERICAL,[10,9]),(NUMERICAL,[10,9,float("nan")])):
            ref=dict(sample_location="USA",observation_state=state,value=values)
            with self.subTest(ref=ref),self.assertRaises(AuditError):
                compare_reference_values(raw,ref,SPECS[1])
        ref=dict(sample_location="USA",observation_state=NUMERICAL,value=[10,9,11])
        with self.assertRaises(AuditError):
            compare_reference_values(dict(val=None,lower=None,upper=None),ref,SPECS[1])
        with self.assertRaises(AuditError):
            compare_reference_values(raw,dict(ref,sample_location=MISSING_LOCATION),MISSING_SPEC)

    def test_missing_source_not_a_renderable_numeric_result(self):
        for presented in ({"yll_rate":0,"lower":0,"upper":0},{"yll_rate":None,"lower":None,"upper":None}):
            with self.assertRaises(AuditError):
                check_triple(presented,dict(val=None,lower=None,upper=None))

    def test_scope_detects_missing_and_extra(self):
        for rows in ({("a",):1},{("b",):1,("a",):2}):
            with self.assertRaises(AuditError): require_exact(rows,{("b",):1},"case")

    def test_duplicate_lineage_never_collapsed(self):
        with self.assertRaises(AuditError): index([{"fips":"55079"},{"fips":"55079"}],("fips",))

    def test_triple_and_null_mismatch(self):
        raw={"val":10,"lower":8,"upper":12}
        check_triple({"yll_rate":10,"lower":8,"upper":12},raw)
        with self.assertRaises(AuditError): check_triple({"yll_rate":10,"lower":9,"upper":12},raw)
        with self.assertRaises(AuditError): equal(None,0,"missing")
        with self.assertRaises(AuditError): equal(float("inf"),float("inf"),"invalid")

    def test_rank_ties_and_display_order(self):
        raw={("55079",):{"val":5},("56001",):{"val":5},("04027",):{"val":6}}
        self.assertEqual(rank_expected(raw),{("04027",):(1,1),("55079",):(2,2),("56001",):(2,3)})

    def test_source_partition_identity(self):
        row={"source_file":FILENAME,"year":2019,"sex_name":"Both"}
        self.assertEqual(source_partition(row,"BURDEN"),"sampled_records_only")
        for bad in (dict(row,year=2018),dict(row,sex_name="Male"),dict(row,source_file=FILENAME.replace("BURDEN","PAF"))):
            with self.assertRaises(AuditError): source_partition(bad,"BURDEN")

    def test_reference_reconciles_all_predeclared_cells_and_rejects_mutation(self):
        from ai.provenance_registry import EXPECTED_INVENTORY_COUNT,EXPECTED_INVENTORY_SHA256
        inventory={"file_count":EXPECTED_INVENTORY_COUNT,"sha256":EXPECTED_INVENTORY_SHA256,"matches_packet1":True}
        samples=[]; raw_by_file={}
        for spec in SPECS:
            name=filename(spec); _,year,sex,race,age,mid,metric,cause,subtype=spec
            refs=[]; raw=[]
            for i,key in enumerate(LOCATIONS):
                rec=dict(location_id=102 if key=="USA" else 94063 if key=="04027" else 1000+i,location_name="Yuma County (Arizona)" if key=="04027" else key,
                         fips=None if key=="USA" else key,sex_id={"BOTH":3,"FEMALE":2,"MALE":1}[sex],
                         sex_name=sex.title(),race_id=1 if race=="Total" else 2,race_name=race,
                         age_group_id=38 if age.startswith("20") else 17,age_name=age,year=year,
                         measure_id=mid,measure_name="synthetic measure",metric_id=metric,metric_name="synthetic metric",
                         cause_id=cause,cause_name=None if cause is None else "synthetic cause",subtype=subtype,
                         source_file=name,dataset=dataset(spec),sample_location=key,
                         observation_state=expected_state(spec,key),
                         value=[None]*3 if expected_state(spec,key)==MISSING else [10.,9.,11.])
                refs.append(rec)
                raw.append({**rec,"metric":subtype,**dict(zip(("val","lower","upper"),rec["value"]))})
            raw.append(dict(raw[-1], fips="04012",location_name="La Paz County (Arizona)"))
            samples.append(dict(source_file=name,sha256="a"*64,bytes=100,records=refs))
            raw_by_file[name]=raw
        report=dict(sample_version=VERSION,status="EXTRACTED",records=48,inventory=inventory,samples=samples,**EXPECTED_COUNTS)
        def rows(conn,sql,params=()):
            if "ihme.import_log" in sql:
                return [dict(file_name=name,file_size_bytes=100) for name in raw_by_file]
            return raw_by_file[params[0]]
        with patch("scripts.utilities.v1_4_lineage_audit.records",side_effect=rows), patch(
                "scripts.utilities.v1_4_lineage_audit.exact_source_rows",side_effect=rows), patch(
                "scripts.utilities.v1_4_lineage_audit.assess_inventory",return_value=SimpleNamespace(matches_packet1=True)):
            result=source_reference(None,report)
            self.assertEqual(result["records"],48)
            self.assertEqual(result["shared_geography"]["additional_records_checked"],12)
            alias=raw_by_file[filename(SPECS[1])][-1]
            alias["val"]=20
            with self.assertRaises(AuditError): source_reference(None,report)
            alias["val"]=10.
            alias["fips"]="04027"
            with self.assertRaises(AuditError): source_reference(None,report)
            alias["fips"]="04012"
            for k,v in EXPECTED_COUNTS.items(): self.assertEqual(result[k],v)
            self.assertFalse(result["missing_observations"][0]["numerical_estimate_available"])
            missing_raw=raw_by_file[filename(MISSING_SPEC)][2]
            missing_raw["val"]=0
            with self.assertRaises(AuditError): source_reference(None,report)
            missing_raw["val"]=None
            rows_for_missing=raw_by_file[filename(MISSING_SPEC)]
            removed=rows_for_missing.pop(2)
            with self.assertRaises(AuditError): source_reference(None,report)
            rows_for_missing.insert(2,removed)
            rows_for_missing.append(removed.copy())
            with self.assertRaises(AuditError): source_reference(None,report)
            rows_for_missing.pop()
            report["missing_records"]=0
            with self.assertRaises(AuditError): source_reference(None,report)
            report["missing_records"]=1
            report["sample_version"]="1.4-packet5-sample-v1"
            with self.assertRaises(AuditError): source_reference(None,report)
            report["sample_version"]=VERSION
            report["samples"][0]["records"][0]["value"][0]=999
            with self.assertRaises(AuditError): source_reference(None,report)

    def test_reviewed_negative_interval_fidelity_not_interpretation(self):
        from ai.scientific_safety import yll_interval_issue
        from ai.scientific_integration import review_observations
        from ai.constraint_contract import ConstraintViolation
        raw=dict(REVIEWED_INTERVAL_IDENTITY, **dict(zip(("val","lower","upper"),REVIEWED_INTERVAL_VALUES)))
        out=dict(zip(("yll_rate","lower","upper"),REVIEWED_INTERVAL_VALUES))
        result=reviewed_interval_fidelity(out,raw)
        self.assertEqual(result["source_fidelity"],"PASS")
        self.assertEqual(result["scientific_interpretation"],"BLOCKED")
        with self.assertRaises(AuditError): check_triple(out,raw)
        for bad in (dict(raw,cause_id=493),dict(raw,lower=-58),dict(raw,fips="04027"),dict(raw,year=2018)):
            with self.assertRaises(AuditError): reviewed_interval_fidelity(out,bad)
        with self.assertRaises(AuditError): reviewed_interval_fidelity(dict(out,lower=0),raw)
        for bad in (out,dict(out,lower=None),dict(out,lower=float("nan")),dict(out,lower=115),{"yll_rate":1}):
            frame=pd.DataFrame([bad])
            self.assertIsNotNone(yll_interval_issue(frame))
            with self.assertRaises(ConstraintViolation):
                review_observations(SimpleNamespace(source_function="get_top_causes", data=frame, parameters={}))
        valid=pd.DataFrame([dict(out,lower=0)])
        self.assertIsNone(yll_interval_issue(valid))
        self.assertIn("source_coverage",review_observations(SimpleNamespace(source_function="get_top_causes",data=valid,parameters={})))

    def test_composite_geography_distinguishes_reviewed_alias_from_duplicate(self):
        yuma=dict(location_id=94063,fips="04027")
        alias=dict(location_id=94063,fips="04012")
        nation=dict(location_id=102,fips=None)
        self.assertEqual(set(geographic_index([yuma,alias,nation])),{(94063,"04027"),(94063,"04012"),(102,"USA")})
        with self.assertRaises(AuditError): geographic_index([yuma,dict(yuma)])
        with self.assertRaises(SampleError): geographic_index([dict(nation,fips="04027")])

    def test_production_and_same_input_refused(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td)
            warehouse=base/"warehouse.duckdb"; warehouse.write_bytes(b"test")
            ref=base/"reference.json"; ref.write_text("{}")
            with self.assertRaises(ValueError): validate_paths(warehouse,ref,base/"report.json",root=base/"repo",production=warehouse)
            with self.assertRaises(ValueError): validate_paths(warehouse,ref,ref,root=base/"repo",production=base/"production")
            self.assertEqual(validate_paths(warehouse,ref,base/"report.json",root=base/"repo",production=base/"production")[0],warehouse)
            Path(str(warehouse)+".wal").touch()
            with self.assertRaises(ValueError): validate_paths(warehouse,ref,base/"report.json",root=base/"repo",production=base/"production")


class ConnectionChecks(unittest.TestCase):
    def test_real_connection_read_only_and_external_access_disabled(self):
        import duckdb
        from scripts.utilities.qualification_contract import source_fingerprint
        with tempfile.TemporaryDirectory() as td:
            w=Path(td)/"fixture.duckdb"
            with duckdb.connect(str(w)) as conn:
                conn.execute("CREATE TABLE data AS SELECT 1 AS x")
            before=source_fingerprint(w)
            with connect_isolated(w,td) as conn:
                self.assertEqual(conn.execute("SELECT x FROM data").fetchone(),(1,))
                self.assertFalse(conn.execute("SELECT current_setting('enable_external_access')").fetchone()[0])
                with self.assertRaises(duckdb.Error): conn.execute("INSERT INTO data VALUES (2)")
            self.assertEqual(source_fingerprint(w),before)


class DuckDBChecks(unittest.TestCase):
    def setUp(self):
        import duckdb
        self.db=duckdb.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE SCHEMA analytics; CREATE SCHEMA ihme; CREATE SCHEMA places; CREATE SCHEMA geography")
        self.db.execute("""CREATE TABLE analytics.vw_current_county_lookup(fips VARCHAR,location_id INT,location_name VARCHAR,is_rankable BOOLEAN);
        INSERT INTO analytics.vw_current_county_lookup VALUES ('55079',1,'Milwaukee',TRUE),('04027',2,'Yuma',TRUE),('56001',3,'Albany',TRUE);
        CREATE TABLE ihme.burden(fips VARCHAR,location_id INT,location_name VARCHAR,cause_id INT,cause_name VARCHAR,year INT,
                sex_id INT,sex_name VARCHAR,race_id INT,race_name VARCHAR,age_group_id INT,age_name VARCHAR,
                measure_id INT,measure_name VARCHAR,metric_id INT,metric_name VARCHAR,source_file VARCHAR,val DOUBLE,lower DOUBLE,upper DOUBLE);
        CREATE TABLE places.estimates(geoid VARCHAR,geography_level VARCHAR,measurement_year INT,release_year INT,measure_id VARCHAR,
                carry_forward BOOLEAN,source_file VARCHAR,age_adjusted_prevalence DOUBLE,age_adjusted_ci_lower DOUBLE,age_adjusted_ci_upper DOUBLE);
        CREATE TABLE places.measures(measure_id VARCHAR,canonical_name VARCHAR,unit VARCHAR);
        INSERT INTO places.measures VALUES ('CHD','Coronary heart disease','Percent');
        CREATE TABLE geography.rucc_2023(fips VARCHAR,rucc_code INT,source_year INT,metro_status VARCHAR,adjacency_status VARCHAR);
        INSERT INTO geography.rucc_2023 VALUES ('55079',1,2023,'Metro','Metro'),('04027',4,2023,'Nonmetro','Adjacent'),('56001',5,2023,'Nonmetro','Not adjacent');
        CREATE TABLE analytics.vw_current_county_cause_rankings(fips VARCHAR,location_name VARCHAR,cause_id INT,cause_name VARCHAR,
                 year INT,yll_rate DOUBLE,lower DOUBLE,upper DOUBLE,national_county_rank INT,national_display_order INT,
                 counties_with_estimate INT,burden_percentile DOUBLE);
        """)
        for i,fips in enumerate(("55079","04027","56001"),1):
            v=40-i*10
            for sex_id,sex in ((3,"Both"),(1,"Male"),(2,"Female")):
                value=v if sex_id==3 else v+sex_id
                fn=FILENAME.replace("BOTH",sex.upper())
                self.db.execute("INSERT INTO ihme.burden VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                [fips,i,fips,493,"Ischemic heart disease",2019,sex_id,sex,1,"Total",38,"20 plus, age standardized",
                                 4,"YLLs (Years of Life Lost)",3,"Rate",fn,value,value-1,value+1])
            self.db.execute("INSERT INTO analytics.vw_current_county_cause_rankings VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                            [fips,fips,493,"Ischemic heart disease",2019,v,v-1,v+1,i,i,3,100-i*20])
            self.db.execute("INSERT INTO places.estimates VALUES (?,?,?,?,?,?,?,?,?,?)",
                            [fips,"county",2019,2021,"CHD",False,"CDC.csv",i+3,i+2,i+4])
        self.db.execute("""CREATE VIEW analytics.vw_county_rankings_display AS
            SELECT r.*, g.location_id, 1 AS county_cause_rank, 1 AS county_display_order
            FROM analytics.vw_current_county_cause_rankings r JOIN analytics.vw_current_county_lookup g USING(fips)""")
        from app import data_access
        self.access=data_access
        p=patch.object(data_access,"run_query",lambda sql,parameters=None:self.db.execute(sql,list(parameters or ())).fetchdf())
        p.start(); self.addCleanup(p.stop)
        for n in ("get_county_ranking","get_county_disparity_ranking","get_places_ihme_county_context","get_places_ihme_rurality_comparison","get_county_cause_record","get_cause_trend"):
            p=patch.object(data_access,n,getattr(data_access,n).__wrapped__)
            p.start(); self.addCleanup(p.stop)
        self.audit=RouteAudit(self.db,data_access)

    def test_exact_source_rows_distinguish_real_sql_null_from_nan(self):
        ref=dict(sample_location=MISSING_LOCATION,observation_state=MISSING,value=[None]*3)
        raw=exact_source_rows(self.db,"SELECT NULL::DOUBLE AS val, NULL::DOUBLE AS lower, NULL::DOUBLE AS upper",())[0]
        self.assertEqual(compare_reference_values(raw,ref,MISSING_SPEC),MISSING)
        raw=exact_source_rows(self.db,"SELECT 'NaN'::DOUBLE AS val, NULL::DOUBLE AS lower, NULL::DOUBLE AS upper",())[0]
        with self.assertRaises(AuditError): compare_reference_values(raw,ref,MISSING_SPEC)

    def test_actual_ranking_excludes_missing_row_and_rejects_false_zero(self):
        self.db.execute("UPDATE ihme.burden SET val=NULL,lower=NULL,upper=NULL WHERE fips='56001' AND sex_id=3")
        self.db.execute("DELETE FROM analytics.vw_current_county_cause_rankings WHERE fips='56001'")
        self.db.execute("UPDATE analytics.vw_current_county_cause_rankings SET counties_with_estimate=2")
        self.audit.ranking(493,2019)
        self.db.execute("""INSERT INTO analytics.vw_current_county_cause_rankings VALUES
            ('56001','56001',493,'Ischemic heart disease',2019,0,0,0,3,3,3,0)""")
        with self.assertRaises(AuditError): self.audit.ranking(493,2019)

    def test_actual_snapshot_and_trend(self):
        self.audit.snapshot("55079",493,2019)
        self.db.execute("""INSERT INTO ihme.burden SELECT * REPLACE (2018 AS year,replace(source_file,'2019_BOTH','2018_BOTH') AS source_file)
             FROM ihme.burden WHERE fips='55079' AND sex_id=3""")
        self.db.execute("""INSERT INTO analytics.vw_current_county_cause_rankings SELECT * REPLACE (2018 AS year)
             FROM analytics.vw_current_county_cause_rankings WHERE fips='55079'""")
        self.audit.trend("55079",493)
        self.db.execute("DELETE FROM analytics.vw_current_county_cause_rankings WHERE fips='55079' AND year=2018")
        with self.assertRaises(AuditError): self.audit.trend("55079",493)

    def test_actual_ranking_and_denominator(self):
        self.audit.ranking(493,2019)
        self.assertEqual(self.audit.matched,3)
        self.db.execute("UPDATE analytics.vw_current_county_cause_rankings SET counties_with_estimate=20")
        with self.assertRaises(AuditError): self.audit.ranking(493,2019)

    def test_actual_ranking_dropped_county(self):
        self.db.execute("DELETE FROM analytics.vw_current_county_cause_rankings WHERE fips='55079'")
        with self.assertRaises(AuditError): self.audit.ranking(493,2019)

    def test_actual_ranking_duplicate_raw_including_null(self):
        self.db.execute("""INSERT INTO ihme.burden SELECT * REPLACE (NULL::DOUBLE AS val)
             FROM ihme.burden WHERE fips='55079' AND sex_id=3""")
        with self.assertRaises(AuditError): self.audit.ranking(493,2019)

    def test_actual_disparity_orientation_and_raw_duplicate(self):
        self.audit.disparity(493,2019,"Sex",1,2)
        self.assertEqual(self.audit.matched,6)
        self.db.execute("INSERT INTO ihme.burden SELECT * FROM ihme.burden WHERE fips='55079' AND sex_id=1")
        with self.assertRaises(AuditError): self.audit.disparity(493,2019,"Sex",1,2)

    def test_actual_rurality_recomputation(self):
        self.audit.rurality("CHD",493,2019)
        self.assertEqual(self.audit.matched,6)
        actual=self.access.get_places_ihme_rurality_comparison("CHD",2019,493,2019)
        actual.loc[0,"mean_ihme_yll_rate"]+=1
        with patch.object(self.access,"get_places_ihme_rurality_comparison",return_value=actual):
            with self.assertRaises(AuditError): self.audit.rurality("CHD",493,2019)


if __name__=="__main__":
    unittest.main(verbosity=2)
