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
)
from scripts.utilities.v1_4_lineage_audit import (
    AuditError,RouteAudit,index,equal,require_exact,rank_expected,source_partition,check_triple,source_reference,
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
                rec=dict(location_id=102 if key=="USA" else 1000+i,location_name=key,
                         fips=None if key=="USA" else key,sex_id={"BOTH":3,"FEMALE":2,"MALE":1}[sex],
                         sex_name=sex.title(),race_id=1 if race=="Total" else 2,race_name=race,
                         age_group_id=38 if age.startswith("20") else 17,age_name=age,year=year,
                         measure_id=mid,measure_name="synthetic measure",metric_id=metric,metric_name="synthetic metric",
                         cause_id=cause,cause_name=None if cause is None else "synthetic cause",subtype=subtype,
                         source_file=name,dataset=dataset(spec),sample_location=key,value=[10.,9.,11.])
                refs.append(rec)
                raw.append({**rec,"metric":subtype,"val":10.,"lower":9.,"upper":11.})
            samples.append(dict(source_file=name,sha256="a"*64,bytes=100,records=refs))
            raw_by_file[name]=raw
        report=dict(sample_version=VERSION,status="EXTRACTED",records=48,inventory=inventory,samples=samples)
        def rows(conn,sql,params=()):
            if "ihme.import_log" in sql:
                return [dict(file_name=name,file_size_bytes=100) for name in raw_by_file]
            return raw_by_file[params[0]]
        with patch("scripts.utilities.v1_4_lineage_audit.records",side_effect=rows), patch(
                "scripts.utilities.v1_4_lineage_audit.assess_inventory",return_value=SimpleNamespace(matches_packet1=True)):
            self.assertEqual(source_reference(None,report)["records"],48)
            report["samples"][0]["records"][0]["value"][0]=999
            with self.assertRaises(AuditError): source_reference(None,report)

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
