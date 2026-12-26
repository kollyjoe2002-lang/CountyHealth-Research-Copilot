"""Run mandatory credential-free checks, not real-data release qualification."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utilities.qualification_contract import (
    OFFLINE, candidate_identity, runtime_identity, inventory_errors, offline_environment,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    identity = candidate_identity(ROOT, args.candidate_sha)
    runtime = runtime_identity(ROOT)
    missing = inventory_errors(p.stem for p in (ROOT / "scripts/utilities").glob("check_*.py"))
    results = {}
    with tempfile.TemporaryDirectory() as home:
        env = offline_environment(ROOT)
        env.update(HOME=home, USERPROFILE=home)
        for name in sorted(OFFLINE):
            try:
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/utilities" / f"{name}.py")],
                    cwd=ROOT, env=env, capture_output=True, timeout=600)
                results[name] = {"status": "PASS" if result.returncode == 0 else "FAIL",
                                 "exit": result.returncode}
            except subprocess.TimeoutExpired:
                results[name] = {"status": "FAIL", "reason": "timeout"}
            print(name, results[name]["status"], flush=True)
    for name, cmd in (("compileall", [sys.executable, "-m", "compileall", "-q", "ai", "app", "scripts"]),
                      ("git_diff_check", ["git", "diff", "--check"])):
        results[name] = {"status": "PASS" if subprocess.run(cmd, cwd=ROOT).returncode == 0 else "FAIL"}
    after = candidate_identity(ROOT, args.candidate_sha)
    passed = (identity["status"] == runtime["status"] == "PASS" and
              after == identity and not missing and all(x["status"] == "PASS" for x in results.values()))
    report = {"candidate": identity, "candidate_after": after, "runtime": runtime,
              "missing_checks": missing, "results": results, "offline_ci_passed": passed,
              "release_qualified": False}
    if args.report.resolve().is_relative_to(ROOT) or args.report.is_symlink():
        parser.error("Report must be a new file outside the checkout")
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
