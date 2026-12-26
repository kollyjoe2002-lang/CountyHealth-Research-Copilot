"""Offline adversarial tests for the auditable release controls."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.utilities.qualification_contract import (
    EXPECTED_CHECKS, OFFLINE, inventory_errors, candidate_identity,
    source_fingerprint, validate_outputs, offline_environment, runtime_identity,
    input_integrity_status,
)
from ai.release_readiness import classify_release, REQUIRED_RELEASE_GATES, NOT_READY, READY_DISABLED


class QualificationTests(unittest.TestCase):
    def test_full_inventory(self):
        actual = {p.stem for p in (ROOT / "scripts/utilities").glob("check_*.py")}
        self.assertEqual(inventory_errors(actual), [])
        self.assertTrue(OFFLINE <= EXPECTED_CHECKS)
        self.assertIn("check_packet4_release_qualification", OFFLINE)

    def test_deleted_check_detected(self):
        self.assertEqual(inventory_errors(EXPECTED_CHECKS - {"check_constraint_safety"}),
                         ["check_constraint_safety"])

    def test_missing_sha_never_certifies(self):
        self.assertEqual(candidate_identity(ROOT, None)["status"], "BLOCKED")

    def test_wrong_sha_never_certifies(self):
        self.assertEqual(candidate_identity(ROOT, "0" * 40)["status"], "FAIL")

    def test_unrelated_history_never_certifies(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d)
            subprocess.run(["git", "init", "-q", str(r)], check=True)
            subprocess.run(["git", "-C", d, "-c", "user.name=Test", "-c",
                            "user.email=test@example.invalid", "commit", "-qm", "test",
                            "--allow-empty"], check=True)
            sha = subprocess.check_output(["git", "-C", d, "rev-parse", "HEAD"], text=True).strip()
            self.assertEqual(candidate_identity(r, sha)["status"], "FAIL")

    def test_unpinned_python(self):
        with patch("scripts.utilities.qualification_contract.sys.version_info", (3, 12, 0)):
            self.assertEqual(runtime_identity(ROOT)["status"], "BLOCKED")

    def test_no_offline_credentials(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fake", "AWS_SESSION_TOKEN": "fake",
                                     "GITHUB_TOKEN": "fake", "EPICOUNTY_INTERNAL_TEST_TOKEN": "fake"}):
            env = offline_environment(ROOT)
            self.assertFalse(set(env) & {"OPENAI_API_KEY", "AWS_SESSION_TOKEN",
                                        "GITHUB_TOKEN", "EPICOUNTY_INTERNAL_TEST_TOKEN"})

    def test_same_length_input_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "data"
            p.write_bytes(b"abc")
            first = source_fingerprint(p)
            p.write_bytes(b"xyz")
            os.utime(p, ns=(first["mtime_ns"], first["mtime_ns"]))
            self.assertNotEqual(first["sha256"], source_fingerprint(p)["sha256"])

    def test_output_cannot_overwrite_input_or_hardlink(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "repo"
            root.mkdir()
            p = Path(d) / "input"
            p.write_bytes(b"data")
            alias = Path(d) / "alias"
            os.link(p, alias)
            for output in (p, alias):
                with self.assertRaises(ValueError):
                    validate_outputs(root, Path(d) / "logs", [output], [p])

    def test_nonempty_log_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            logs = base / "logs"
            logs.mkdir()
            (logs / "old.log").touch()
            with self.assertRaises(ValueError):
                validate_outputs(base / "repo", logs, [base / "report"], [])

    def test_output_in_checkout_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            with self.assertRaises(ValueError):
                validate_outputs(base, base / "logs", [base / "report"], [])

    def test_input_integrity_requires_warehouse(self):
        self.assertEqual(input_integrity_status(False, {}, {}), "BLOCKED")
        self.assertEqual(input_integrity_status(True, {}, {}), "BLOCKED")
        self.assertEqual(input_integrity_status(True, {"0": "a"}, {"0": "a"}), "PASS")
        self.assertEqual(input_integrity_status(True, {"0": "a"}, {"0": "b"}), "FAIL")

    def test_fresh_outputs_permitted(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            validate_outputs(base / "repo", base / "logs", [base / "report"], [])

    def test_new_gates_block_release(self):
        names = ("candidate_identity", "pinned_runtime", "audit_input_integrity",
                 "check_inventory", "check_packet4_release_qualification")
        rows = [{"gate": name, "status": "PASS"} for name in REQUIRED_RELEASE_GATES]
        self.assertEqual(classify_release(rows, {}), READY_DISABLED)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, REQUIRED_RELEASE_GATES)
                self.assertEqual(classify_release(
                    [dict(r, status="BLOCKED") if r["gate"] == name else r for r in rows], {}), NOT_READY)


if __name__ == "__main__":
    unittest.main()
