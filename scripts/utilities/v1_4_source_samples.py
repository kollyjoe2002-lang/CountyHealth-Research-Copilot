"""Fixed, independently extracted source sample; standard library only.

Run on the operator's original CSV directory. No database, API, transformed
warehouse export, or replacement values are accepted by this extractor.
"""
import argparse
import csv
from dataclasses import asdict
from decimal import Decimal
import json
from math import isfinite
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ai.provenance_registry import assess_inventory
from scripts.utilities.qualification_contract import source_fingerprint

PREFIX = "IHME_USA_BMI_COUNTY_RACE_ETHNICITY_2000_2019_"
# The national control plus three predeclared counties in different states.
LOCATIONS = ("USA", "55079", "56001", "04027")
# family, year, sex, race, age, measure ID, metric ID, cause ID, BMI subtype
SPECS = (
    ("BURDEN_CVD_IHD", 2000, "BOTH", "Total", "20 plus, age standardized", 4, 3, 493, None),
    ("BURDEN_CVD_IHD", 2019, "BOTH", "Total", "20 plus, age standardized", 4, 3, 493, None),
    ("BURDEN_CVD_IHD", 2010, "FEMALE", "Total", "60 to 64", 4, 3, 493, None),
    ("BURDEN_CVD_IHD", 2019, "MALE", "Total", "20 plus, age standardized", 4, 3, 493, None),
    ("BURDEN_DIABETES", 2019, "BOTH", "Non-Latino, Black", "20 plus, age standardized", 4, 3, 587, None),
    ("BURDEN_NEO_COLORECTAL", 2019, "BOTH", "Total", "20 plus, age standardized", 4, 3, 441, None),
    ("PAF_CVD_IHD", 2019, "BOTH", "Total", "20 plus, age standardized", 4, 2, 493, None),
    ("PAF_DIABETES", 2019, "BOTH", "Total", "20 plus, age standardized", 4, 2, 587, None),
    ("PAF_NEO_COLORECTAL", 2019, "BOTH", "Total", "20 plus, age standardized", 4, 2, 441, None),
    ("MEAN_BMI", 2019, "BOTH", "Total", "20 plus, age standardized", 19, 1, None, "mean BMI"),
    ("OBESITY", 2019, "BOTH", "Total", "20 plus, age standardized", 5, 3, None, "obesity"),
    ("OVERWEIGHT", 2019, "BOTH", "Total", "20 plus, age standardized", 5, 3, None, "overweight"),
)
VERSION = "1.4-packet5-sample-v1"


class SampleError(ValueError):
    pass


def filename(spec):
    family, year, sex, *_ = spec
    version = "Y2026M03D18" if family.startswith(("BURDEN_", "PAF_")) else "Y2026M01D06"
    return f"{PREFIX}{family}_{year}_{sex}_{version}.CSV"


def dataset(spec):
    return spec[0].split("_")[0] if spec[0].startswith(("BURDEN_", "PAF_")) else "BMI"


def integer(value):
    if isinstance(value, bool) or value is None:
        raise SampleError("Invalid source identifier")
    dec = Decimal(str(value))
    if not dec.is_finite() or dec != dec.to_integral_value():
        raise SampleError("Invalid source identifier")
    return int(dec)


def location(row):
    if integer(row["location_id"]) == 102:
        if row.get("fips") not in (None, ""):
            raise SampleError("National control has unexpected FIPS")
        return "USA"
    value = row.get("fips")
    if not value:
        return None
    n = integer(value)
    return f"{n:05d}" if 0 < n < 100000 else None


def triple(row):
    vals = tuple(float(row[k]) for k in ("val", "lower", "upper"))
    if not all(isfinite(v) for v in vals) or not 0 <= vals[1] <= vals[0] <= vals[2]:
        raise SampleError("Invalid estimate or uncertainty bounds")
    return vals


def matches(row, spec):
    _, year, sex, race, age, mid, metric, cause, subtype = spec
    return (integer(row["year"]) == year and row["sex_name"] == sex.title()
            and row["race_name"] == race and row["age_name"] == age
            and integer(row["measure_id"]) == mid and integer(row["metric_id"]) == metric
            and (integer(row["cause_id"]) == cause if cause is not None else row.get("metric") == subtype))


def extract_file(path, spec):
    before = source_fingerprint(path)
    if path.name != filename(spec):
        raise SampleError("Incorrect sample filename")
    results = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise SampleError("Missing or duplicate CSV headers")
        for row in reader:
            key = location(row)
            if key not in LOCATIONS or not matches(row, spec):
                continue
            if key in results:
                raise SampleError(f"Duplicate exact sample key: {path.name} {key}")
            fields = ("location_id", "location_name", "sex_id", "sex_name", "race_id", "race_name",
                      "age_group_id", "age_name", "year", "measure_id", "measure_name", "metric_id", "metric_name")
            record = {k: row[k] for k in fields}
            for k in ("location_id", "sex_id", "race_id", "age_group_id", "year", "measure_id", "metric_id"):
                record[k] = integer(record[k])
            record.update(fips=None if key == "USA" else key,
                          cause_id=spec[7], cause_name=row.get("cause_name"), subtype=spec[8],
                          value=list(triple(row)), dataset=dataset(spec), source_file=path.name,
                          sample_location=key)
            results[key] = record
    if source_fingerprint(path) != before:
        raise SampleError("Original source file changed during extraction")
    if set(results) != set(LOCATIONS):
        raise SampleError(f"Missing predeclared source rows: {path.name} {sorted(set(LOCATIONS)-set(results))}")
    return {"source_file": path.name, "sha256": before["sha256"], "bytes": before["bytes"],
            "records": [results[k] for k in LOCATIONS]}


def extract(source):
    files = {}
    for path in source.rglob("*"):
        if path.is_file() and path.suffix.upper() == ".CSV":
            if path.is_symlink() or path.name in files:
                raise SampleError("Ambiguous source inventory")
            files[path.name] = path
    inventory = assess_inventory((name, path.stat().st_size) for name, path in files.items())
    if not inventory.matches_packet1:
        raise SampleError("Original filename/size inventory does not match Packet 1")
    samples = [extract_file(files[filename(spec)], spec) for spec in SPECS]
    if assess_inventory((name, path.stat().st_size) for name, path in files.items()) != inventory:
        raise SampleError("Original inventory changed during extraction")
    return {"sample_version": VERSION, "status": "EXTRACTED", "inventory": asdict(inventory),
            "samples": samples, "records": len(SPECS)*len(LOCATIONS),
            "external_authenticity_certified": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if not args.source_dir.is_dir() or args.output.resolve().is_relative_to(args.source_dir.resolve()):
        p.error("Source directory must exist; output must be outside it")
    if args.output.exists() or args.output.is_symlink():
        p.error("Output must be a new file")
    result = extract(args.source_dir)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"Extracted {result['records']} fixed source records; source authenticity not certified.")
    print("Reference SHA256:", source_fingerprint(args.output)["sha256"])


if __name__ == "__main__":
    main()
