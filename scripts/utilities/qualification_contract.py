"""Shared qualification controls; no warehouse or provider access."""
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re
import subprocess
import sys

FROZEN_BASE = "4b7c4e0347bfb223811b7ccfefc627d656fec495"
APPROVED_PACKET3 = "33f1fc066192ec228e43e1ee5c9c95d16406b591"
OFFLINE=set('''check_scientific_runtime_integrity check_constraint_safety check_evidence_integrity check_capability_registry check_evidence_semantics check_query_contracts
check_multidimensional_analytics check_multidimensional_semantic check_conversational_core
check_research_experience check_activation_contracts check_release_contracts
check_request_policy check_v1_2_lay_language check_ai_classifier check_ai_planner
check_feedback_store check_feedback_summary check_telemetry_summary check_telemetry_scope_filter
check_telemetry_provenance check_research_report_beta_provenance check_exporter_figure_fallback
check_report_provenance check_places_schema check_packet4_release_qualification
check_v1_4_provenance_registry check_v1_4_coverage_contract check_v1_4_scientific_integration check_v1_4_lineage_audit
check_v1_4_signed_uncertainty check_v1_4_risk_attribution check_v1_4_attribution_lineage check_v1_4_scientific_presentation check_v1_4_release_qualification_remediation check_v1_4_temporal_constraint_safety'''.split())

EXPECTED_CHECKS = frozenset("""
check_v1_4_temporal_constraint_safety
check_v1_4_release_qualification_remediation
check_v1_4_scientific_presentation
check_v1_4_signed_uncertainty
check_v1_4_risk_attribution
check_v1_4_attribution_lineage
check_v1_4_lineage_audit
check_v1_4_provenance_registry
check_v1_4_coverage_contract
check_v1_4_scientific_integration
check_activation_contracts
check_ai_classifier
check_ai_entailment_judge
check_ai_evidence
check_ai_evidence_claims
check_ai_executor
check_ai_exporter
check_ai_figures
check_ai_formatter
check_ai_full_chain_all_intents
check_ai_full_interpretation_chain
check_ai_interpretation_input
check_ai_interpretation_provider
check_ai_interpretation_validator
check_ai_negative_cases
check_ai_openai_interpretation
check_ai_planner
check_ai_report_writer
check_ai_research_assistant
check_ai_resolver
check_ai_semantic_entailment
check_all_causes_relationship
check_bmi_analytics
check_burden_paf_analytics
check_burden_paf_gaps
check_burden_structure
check_capability_registry
check_constraint_safety
check_conversational_core
check_county_profile
check_county_ranking_access
check_county_resolution
check_current_rankings
check_data_access
check_demographic_group_resolution
check_disparity_finder
check_display_labels
check_evidence_integrity
check_evidence_language_guardrails
check_evidence_semantics
check_exporter_figure_fallback
check_feedback_store
check_feedback_summary
check_file_row_counts
check_geography
check_geography_harmonization
check_geojson_match
check_metadata
check_multidimensional_analytics
check_multidimensional_semantic
check_packet4_release_qualification
check_paf_structure
check_places_2020_import
check_places_county_measure_ranking
check_places_county_measure_trend
check_places_county_releases
check_places_county_snapshot
check_places_ihme_age_disparity_context
check_places_ihme_age_disparity_ranking
check_places_ihme_coexistence
check_places_ihme_concept_compatibility
check_places_ihme_county_context
check_places_ihme_county_trend_context
check_places_ihme_cross_source_regression_matrix
check_places_ihme_demographic_disparity_ranking
check_places_ihme_demographic_disparity_trend_context
check_places_ihme_deterministic_suite
check_places_ihme_disparity_semantic
check_places_ihme_disparity_trend_wrappers
check_places_ihme_model_diagnostics
check_places_ihme_positive_deviance
check_places_ihme_race_disparity_context
check_places_ihme_race_disparity_ranking
check_places_ihme_rurality_comparison
check_places_ihme_rurality_semantic
check_places_ihme_semantic
check_places_ihme_sex_disparity_context
check_places_ihme_sex_disparity_ranking
check_places_import_log
check_places_integrated
check_places_metadata
check_places_rucc_adjacent_comparison
check_places_rucc_comparison
check_places_rural_metro_comparison
check_places_schema
check_places_semantic
check_query_contracts
check_ranking_geography
check_rankings
check_release_contracts
check_report_provenance
check_request_policy
check_research_experience
check_research_report_beta_provenance
check_research_telemetry
check_rucc_2023
check_scientific_runtime_integrity
check_semantic_full_chain
check_semantic_parser
check_semantic_stress_matrix
check_telemetry_provenance
check_telemetry_scope_filter
check_telemetry_store
check_telemetry_summary
check_v1_2_lay_language
check_v1_3_live_semantics
check_v1_acceptance_suite
check_v1_export_figure_integration
check_v1_question_matrix
check_v1_streamlit_integration
check_v1_ui_error_states
""".split())


def inventory_errors(names):
    return sorted(EXPECTED_CHECKS - set(names))


def candidate_identity(root, expected):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    try:
        head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
        clean = not git("status", "--porcelain", "--untracked-files=all")
        ancestry = all(subprocess.run(
            ["git", "merge-base", "--is-ancestor", base, head],
            cwd=root, capture_output=True).returncode == 0
            for base in (FROZEN_BASE, APPROVED_PACKET3))
    except (OSError, subprocess.CalledProcessError):
        return {"status": "FAIL", "reason": "Git identity could not be verified"}
    valid = bool(expected and re.fullmatch(r"[0-9a-f]{40}", expected)
                 and expected == head and clean and ancestry)
    return {"status": "PASS" if valid else "BLOCKED" if not expected else "FAIL",
            "head": head, "tree": tree, "expected": expected, "clean": clean,
            "approved_ancestry": ancestry,
            "reason": "Exact clean approved descendant verified" if valid else
            "Exact candidate SHA, clean checkout and approved ancestry required"}


def runtime_identity(root):
    required = {}
    for line in (root / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, version = line.strip().split("==", 1)
        required[name] = version
    packages = {}
    for name, version in required.items():
        try:
            observed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            observed = None
        packages[name] = {"expected": version, "observed": observed}
    pip_ok = subprocess.run([sys.executable, "-m", "pip", "check"],
                            capture_output=True).returncode == 0
    python = ".".join(map(str, sys.version_info[:3]))
    valid = python == "3.11.15" and pip_ok and all(
        x["expected"] == x["observed"] for x in packages.values())
    return {"status": "PASS" if valid else "BLOCKED", "python": python,
            "expected_python": "3.11.15", "packages": packages,
            "pip_check": pip_ok,
            "reason": "Production runtime verified" if valid else
            "Production Python and direct dependency pins not verified"}


def source_fingerprint(path):
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("Input changed while hashing")
    return {"sha256": digest.hexdigest(), "bytes": after.st_size,
            "mtime_ns": after.st_mtime_ns, "inode": after.st_ino,
            "device": after.st_dev}


def input_integrity_status(warehouse_supplied, before, after):
    """No input-integrity pass without the main actual-development source."""
    if before != after:
        return "FAIL"
    if not warehouse_supplied or not before:
        return "BLOCKED"
    return "PASS"


def validate_outputs(root, logs, reports, inputs):
    logs = Path(logs)
    reports = [Path(p) for p in reports]
    if logs.is_symlink() or (logs.exists() and
            (not logs.is_dir() or any(logs.iterdir()))):
        raise ValueError("Logs must be a fresh empty directory")
    if any(p.exists() or p.is_symlink() for p in reports):
        raise ValueError("Reports must be new files")
    resolved = [logs.resolve(), *(p.resolve() for p in reports)]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output paths must differ")
    if any(p.is_relative_to(root.resolve()) for p in resolved):
        raise ValueError("Audit outputs must be outside the source checkout")
    if any(p.is_relative_to(resolved[0]) for p in resolved[1:]):
        raise ValueError("Reports must be outside the log directory")
    for item in inputs:
        p = Path(item).resolve()
        if p.is_relative_to(resolved[0]) or p in resolved:
            raise ValueError("Output would overlap an explicit input")
    if any(Path(p).resolve().is_relative_to(r) for p in reports for r in resolved[1:] if Path(p).resolve()!=r):
        raise ValueError("Report outputs overlap")


def offline_environment(root):
    # Allowlist basic process/runtime settings; no cloud/API credentials.
    allowed = {"PATH", "LANG", "LC_ALL", "TZ", "SYSTEMROOT", "WINDIR",
               "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "MPLBACKEND"}
    return {**{k: v for k, v in os.environ.items() if k in allowed},
            "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1",
            "EPICOUNTY_BETA_LAUNCH_UTC": "2026-09-04T00:00:00+00:00"}
