"""Run the Packet 5 scientific sample audit on an explicitly isolated warehouse.

This is additional evidence, not the live-model release gate or activation.
No credentials, public URL, service operation, database writes or external IO
from DuckDB. Do not run against a live production database.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.utilities.qualification_contract import candidate_identity,runtime_identity,source_fingerprint
from scripts.utilities.v1_4_lineage_audit import run_case_matrix,source_reference,profile_interval_scope

APPROVED_PACKET5="e61188734ce57be5bfb193ea55657457c21ec883"
PRODUCTION=Path("/home/ssm-user/CountyHealth-Research-Copilot/database/countyhealth.duckdb")


def validate_paths(warehouse,reference,output,root=ROOT,production=PRODUCTION):
    if warehouse.is_symlink() or reference.is_symlink() or output.is_symlink():
        raise ValueError("Symbolic-link inputs or output are not allowed")
    w,r,o=map(Path.resolve,(warehouse,reference,output))
    if not w.is_file() or not r.is_file() or w==r:
        raise ValueError("Explicit separate warehouse and reference files required")
    if w.is_relative_to(root.resolve()) or w==production.resolve() or w.stat().st_nlink!=1:
        raise ValueError("Use a separate isolated warehouse copy, not a checkout or production file")
    if production.exists() and w.samefile(production):
        raise ValueError("Warehouse is the production file")
    if Path(str(w)+".wal").exists():
        raise ValueError("Warehouse WAL present; use a consistent isolated copy")
    if o.exists() or o in (w,r) or o.is_relative_to(root.resolve()) or not o.parent.is_dir():
        raise ValueError("Output must be a new file in an existing directory outside the checkout")
    return w,r,o


def connect_isolated(warehouse,temp):
    import duckdb
    return duckdb.connect(str(warehouse),read_only=True,config={
        "enable_external_access":"false","threads":"2","memory_limit":"1GB","temp_directory":str(temp)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-sha",required=True)
    parser.add_argument("--warehouse",required=True,type=Path)
    parser.add_argument("--warehouse-sha256",required=True,help="Previously reviewed isolated-warehouse content digest")
    parser.add_argument("--source-reference",required=True,type=Path)
    parser.add_argument("--source-reference-sha256",required=True,help="Digest independently captured on original-source machine")
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--confirm-isolated",action="store_true",required=True)
    args=parser.parse_args()
    try:
        w,r,o=validate_paths(args.warehouse,args.source_reference,args.output)
        for digest in (args.warehouse_sha256,args.source_reference_sha256):
            if not re.fullmatch(r"[0-9a-f]{64}",digest):
                raise ValueError("Exact lowercase SHA256 required")
        identity=candidate_identity(ROOT,args.candidate_sha)
        runtime=runtime_identity(ROOT)
        ancestry=subprocess.run(["git","merge-base","--is-ancestor",APPROVED_PACKET5,args.candidate_sha],cwd=ROOT,capture_output=True).returncode==0
        if identity["status"]!="PASS" or runtime["status"]!="PASS" or not ancestry:
            raise ValueError("Candidate, approved Packet 5 ancestry or pinned runtime is unverified")
        before={"warehouse":source_fingerprint(w),"reference":source_fingerprint(r)}
        if before["warehouse"]["sha256"]!=args.warehouse_sha256 or before["reference"]["sha256"]!=args.source_reference_sha256:
            raise ValueError("Explicit input digest mismatch")
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    os.umask(0o077)
    result={"candidate":identity,"runtime":runtime,"input_before":before,"sample_concordance":None,
            "cases":[],"release_authorized":False,"multidimensional_activation":False,
            "geographic_universe_externally_certified":False,"cross_source_comparability_certified":False,
            "cdc_places_external_reference_validated":False,"rucc_external_reference_validated":False,
            "source_authenticity_certified":False}
    try:
        with tempfile.TemporaryDirectory(prefix="epicounty-scientific-") as temp:
            with connect_isolated(w,temp) as conn:
                try:
                    result["sample_concordance"]={"status":"PASS",**source_reference(conn,json.loads(r.read_text(encoding="utf-8")))}
                except Exception as exc:
                    from scripts.utilities.v1_4_lineage_audit import AuditError
                    result["sample_concordance"]={"status":"FAIL","reason":str(exc) if isinstance(exc,AuditError) else type(exc).__name__}
                result["cases"]=run_case_matrix(conn)
                result["profile_interval_scope"]=profile_interval_scope(conn)
    except Exception as exc:
        result["execution_error_class"]=type(exc).__name__
    try:
        after={"warehouse":source_fingerprint(w),"reference":source_fingerprint(r)}
        result["input_after"]=after
        result["inputs_unchanged"]=before==after and not Path(str(w)+".wal").exists()
        result["candidate_after"]=candidate_identity(ROOT,args.candidate_sha)
        result["candidate_unchanged"]=result["candidate_after"]==identity
    except Exception as exc:
        result["integrity_error_class"]=type(exc).__name__
        result["inputs_unchanged"]=False
        result["candidate_unchanged"]=False
    cases=result["cases"]
    counts={s:sum(c["status"]==s for c in cases) for s in ("PASS","FAIL")}
    result["case_counts"]=counts
    observations_ok=(result.get("sample_concordance") or {}).get("status")=="PASS" and counts=={"PASS":13,"FAIL":0} and (result.get("profile_interval_scope") or {}).get("status")=="PASS"
    result["sample_audit_passed"]=bool(observations_ok and result["inputs_unchanged"] and result["candidate_unchanged"] and "execution_error_class" not in result)
    result["classification"]="SAMPLED LINEAGE AND MISSINGNESS CONCORDANCE PASSED WITH REVIEWED LIMITATIONS; NOT RELEASE QUALIFIED" if result["sample_audit_passed"] else "SCIENTIFIC SAMPLE AUDIT FAILED; NOT RELEASE QUALIFIED"
    with o.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print(result["classification"])
    print("Source concordance:",result["sample_concordance"])
    print("Sample case counts:",counts)
    return 0 if result["sample_audit_passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
