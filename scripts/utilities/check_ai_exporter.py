from __future__ import annotations

import sys
from pathlib import Path

from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from ai.evidence_integrity import verify_receipt
from ai.scientific_provenance import IHME_PROVENANCE
from ai.classifier import classify_question  # noqa: E402
from ai.executor import execute_plan  # noqa: E402
from ai.exporter import (  # noqa: E402
    save_docx_report,
    save_markdown_report,
)
from ai.planner import build_analysis_plan  # noqa: E402
from ai.report_writer import write_research_report  # noqa: E402
from ai.resolver import resolve_plan  # noqa: E402


OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "validation"
)


QUESTION = (
    "Tell me about Albany County, Wyoming."
)


def validate_export_identity(evidence, report, document, markdown):
    """Validate executed identity and exact provenance in both formats."""
    verify_receipt(evidence, required=True)
    receipt = evidence.receipt
    assert receipt is not None
    executed = dict(receipt.executed)
    assert executed["Operation"] == "County Profile"
    assert executed["Source"] == "IHME"
    assert executed["County FIPS"] == "56001"
    assert executed["Period"] == "2019"
    assert report.title == receipt.title
    assert document.paragraphs[0].text == receipt.title
    assert markdown.splitlines()[0] == "# " + receipt.title
    paragraph_text = "\n".join(p.text for p in document.paragraphs)
    for value in (
        "You asked", "We analyzed (verified execution)", "Executive Summary",
        "Methods", "Key Findings", "Limitations", "Analytical Provenance",
        "Mean BMI", receipt.requested, IHME_PROVENANCE, *receipt.lines(),
    ):
        assert value in paragraph_text, f"DOCX report is missing: {value}"
        assert value in markdown, f"Markdown report is missing: {value}"


def main() -> None:
    print("=" * 80)
    print("AI Report Export Validation")
    print("=" * 80)

    classified = classify_question(
        QUESTION
    )

    plan = build_analysis_plan(
        classified
    )

    resolved = resolve_plan(
        classified,
        plan,
    )

    evidence = execute_plan(
        resolved
    )

    report = write_research_report(
        evidence
    )

    markdown_path = save_markdown_report(
        report,
        OUTPUT_DIR
        / "albany_county_report.md",
    )

    docx_path = save_docx_report(
        report,
        OUTPUT_DIR
        / "albany_county_report.docx",
        include_evidence_tables=True,
        evidence_row_limit=10,
    )

    if not markdown_path.exists():
        raise AssertionError(
            "Markdown report was not created."
        )

    if not docx_path.exists():
        raise AssertionError(
            "DOCX report was not created."
        )

    if markdown_path.stat().st_size == 0:
        raise AssertionError(
            "Markdown report is empty."
        )

    if docx_path.stat().st_size == 0:
        raise AssertionError(
            "DOCX report is empty."
        )

    document = Document(
        docx_path
    )

    validate_export_identity(evidence, report, document, markdown_path.read_text(encoding="utf-8"))

    if len(document.tables) < 1:
        raise AssertionError(
            "DOCX report contains no evidence tables."
        )

    print(
        f"Markdown report: {markdown_path}"
    )

    print(
        f"Markdown bytes: "
        f"{markdown_path.stat().st_size:,}"
    )

    print(
        f"DOCX report: {docx_path}"
    )

    print(
        f"DOCX bytes: "
        f"{docx_path.stat().st_size:,}"
    )

    print(
        f"DOCX paragraphs: "
        f"{len(document.paragraphs):,}"
    )

    print(
        f"DOCX tables: "
        f"{len(document.tables):,}"
    )

    print()
    print("=" * 80)
    print(
        "AI report export validation "
        "completed successfully"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()