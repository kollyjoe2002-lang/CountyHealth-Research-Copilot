from __future__ import annotations

from ai.evidence import interpret_evidence
from ai.citation_metadata import documentation_citation_markdown
from ai.models import (
    AnalysisIntent,
    EvidenceBundle,
    ResearchReport,
)


def _report_title(
    bundle: EvidenceBundle,
) -> str:
    if bundle.receipt is not None:
        return bundle.receipt.title
    if bundle.context.get("multidimensional"):
        return "IHME Multidimensional Research Report (fixture only)"

    title_map = {
        AnalysisIntent.COUNTY_PROFILE:
            "County Public Health Profile",
        AnalysisIntent.TREND_COMPARISON:
            "County Disease-Burden Trend Report",
        AnalysisIntent.DEMOGRAPHIC_DISPARITY:
            "County Demographic Disparity Report",
        AnalysisIntent.COUNTY_RANKING:
            "National County Ranking Report",
        AnalysisIntent.LONG_TERM_CHANGE:
            "Long-Term County Change Report",
    }

    return title_map.get(
        bundle.intent,
        "CountyHealth Research Report",
    )


def _methods_text(
    bundle: EvidenceBundle,
) -> str:
    from ai.evidence_integrity import is_partial
    if is_partial(bundle):
        return "The independent BMI component was checked for complete, ordered source-reported estimates and intervals. Cause components were withheld; source coverage is not certified."
    if bundle.context.get("multidimensional"):
        text = "Read-only deterministic IHME analysis with explicit population filters. Attribution and rate unit scale remain unknown."
        if bundle.context["interpreted_query"]["query"]["geography"]["classification_year"] is not None:
            text += " RUCC 2023 is applied as a fixed geographic classification lens."
        return text

    evidence_domain = str(
        bundle.context.get(
            "evidence_domain",
            "IHME",
        )
    )

    if evidence_domain == "PLACES":
        return (
            "The analysis used validated CDC PLACES county-level "
            "modeled prevalence estimates. PLACES estimates are "
            "derived from BRFSS and related data using small-area "
            "estimation methods. The analysis uses the underlying "
            "measurement year as the analytical year and retains "
            "the PLACES release year as separate provenance metadata."
        )

    if evidence_domain == "PLACES_IHME":
        if bundle.intent == AnalysisIntent.TREND_COMPARISON:
            return (
                "The analysis compared CDC PLACES modeled county-level "
                "prevalence estimates with IHME county-level "
                "years-of-life-lost rates over the requested period. "
                "PLACES prevalence and IHME YLL burden were retained "
                "as distinct measures and were not combined into a "
                "single metric. Same-year comparisons were made only "
                "where both sources contained evidence for the same "
                "analysis year."
            )

        if bundle.intent == AnalysisIntent.RURALITY_COMPARISON:
            return (
                "The analysis compared county groups defined using "
                "USDA Rural-Urban Continuum Codes with CDC PLACES "
                "modeled prevalence estimates and IHME county-level "
                "years-of-life-lost rates. PLACES prevalence and "
                "IHME YLL burden were summarized separately within "
                "each rurality group and were not combined into a "
                "single measure."
            )

        if bundle.intent == AnalysisIntent.DEMOGRAPHIC_DISPARITY:
            group_a_name = str(
                bundle.context.get(
                    "group_a_name",
                    "Group A",
                )
            )

            group_b_name = str(
                bundle.context.get(
                    "group_b_name",
                    "Group B",
                )
            )

            dimension = str(
                bundle.context.get(
                    "dimension",
                    "demographic group",
                )
            )

            return (
                "CDC PLACES county-level prevalence was used as "
                "population-health context, while demographic "
                "disparity estimates were derived from IHME "
                "years-of-life-lost rates. "
                f"The IHME analysis compared {group_a_name} with "
                f"{group_b_name} across the {dimension} dimension. "
                f"The signed disparity gap was calculated as the "
                f"{group_a_name} rate minus the {group_b_name} rate. "
                "The PLACES prevalence estimate itself was not "
                "interpreted as a demographic disparity measure."
            )

        return (
            "The analysis used validated CDC PLACES and IHME "
            "county-level evidence. Measures from the two sources "
            "were retained separately and interpreted according "
            "to their source-specific definitions."
        )

    if bundle.intent == AnalysisIntent.DEMOGRAPHIC_DISPARITY:
        group_a_name = str(
            bundle.context.get(
                "group_a_name",
                "Group A",
            )
        )

        group_b_name = str(
            bundle.context.get(
                "group_b_name",
                "Group B",
            )
        )

        dimension = str(
            bundle.context.get(
                "dimension",
                "demographic group",
            )
        )

        return (
            f"The analysis compared {group_a_name} with "
            f"{group_b_name} using county-level "
            "reported IHME years-of-life-lost rates. "
            f"The comparison dimension was {dimension}. "
            f"The signed disparity gap was calculated as the "
            f"{group_a_name} rate minus the {group_b_name} rate. "
            f"Positive values indicate a higher estimated burden "
            f"for {group_a_name}, while negative values indicate "
            f"a higher estimated burden for {group_b_name}."
        )

    methods_map = {
        AnalysisIntent.COUNTY_PROFILE: (
            "The analysis combined county-level BMI indicators, "
            "reported IHME years-of-life-lost rates, "
            "leading-cause rankings, and long-term cause change. "
            "Only validated current-county records were used."
        ),
        AnalysisIntent.TREND_COMPARISON: (
            "The analysis examined annual county-level "
            "reported IHME years-of-life-lost rates over "
            "the requested period. Absolute and relative changes "
            "were calculated from the first and last available years."
        ),
        AnalysisIntent.COUNTY_RANKING: (
            "The analysis ranked harmonized current U.S. counties "
            "by reported IHME years-of-life-lost rate for "
            "the selected cause and year."
        ),
    }

    return methods_map.get(
        bundle.intent,
        (
            "The report was generated from validated analytical "
            "outputs in the CountyHealth Research Copilot."
        ),
    )


def _limitations(
    bundle: EvidenceBundle,
) -> list[str]:
    if bundle.context.get("multidimensional"):
        from ai.multidimensional_evidence import LIMITATIONS
        return list(LIMITATIONS)

    limitations = [
        (
            "The results are descriptive and do not establish "
            "causation."
        ),
        (
            "County estimates may contain uncertainty, suppression, "
            "or unavailable demographic combinations."
        ),
        (
            "Differences were not treated as statistically significant "
            "unless formal statistical testing was separately performed."
        ),
    ]

    evidence_domain = str(
        bundle.context.get(
            "evidence_domain",
            "IHME",
        )
    )

    if evidence_domain == "PLACES":
        limitations.extend(
            [
                (
                    "CDC PLACES values are modeled prevalence "
                    "estimates rather than direct county survey "
                    "estimates."
                ),
                (
                    "The BRFSS measurement year should be "
                    "distinguished from the CDC PLACES release year."
                ),
            ]
        )

    elif evidence_domain == "PLACES_IHME":
        limitations.extend(
            [
                (
                    "CDC PLACES prevalence and IHME YLL burden are "
                    "different epidemiological measures and should "
                    "not be interpreted as interchangeable."
                ),
                (
                    "CDC PLACES measurement years should be "
                    "distinguished from PLACES release years."
                ),
                (
                    "Cross-source comparisons are descriptive and "
                    "do not establish that differences in PLACES "
                    "prevalence caused differences in IHME burden."
                ),
                (
                    "IHME burden estimates should be interpreted "
                    "with their reported uncertainty and original "
                    "data-release documentation."
                ),
            ]
        )

    else:
        limitations.append(
            "The analysis should be interpreted alongside the original "
            "IHME data-release documentation."
        )

    from ai.scientific_provenance import IHME_PROVENANCE, PLACES_HISTORY, includes_ihme, includes_places
    if includes_ihme(bundle.context):
        limitations.append(IHME_PROVENANCE)
    from ai.scientific_presentation import item_notes, STUDY_SCOPE, MEASURE_SCOPE
    for item in bundle.items:
        for note in item_notes(item):
            if note not in (STUDY_SCOPE, MEASURE_SCOPE) and note not in limitations:
                limitations.append(note)
    if includes_places(bundle.context) and bundle.intent == AnalysisIntent.TREND_COMPARISON:
        limitations.append(PLACES_HISTORY)

    if bundle.intent == AnalysisIntent.DEMOGRAPHIC_DISPARITY:
        group_b_name = str(
            bundle.context.get(
                "group_b_name",
                "Group B",
            )
        )

        limitations.append(
            "Relative disparity estimates use "
            f"{group_b_name} as the reference denominator."
        )

    if bundle.receipt is not None:
        limitations.append(
            "Scientific review is separate from execution verification. "
            "Source lineage and coverage entries describe returned evidence only; "
            "they do not certify completeness, measurement definitions or comparability."
        )

    from ai.evidence_integrity import is_partial
    if is_partial(bundle):
        from ai.scientific_safety import PARTIAL_PROFILE
        limitations.append(PARTIAL_PROFILE)
        limitations.extend(i.withheld.reason for i in bundle.items if i.withheld is not None)
    return limitations


def write_research_report(
    bundle: EvidenceBundle,
) -> ResearchReport:
    """
    Convert an evidence bundle into a structured, deterministic
    research report.

    No generative model is used at this stage.
    """
    from ai.evidence_integrity import verify_receipt
    verify_receipt(bundle)
    findings = interpret_evidence(bundle)

    if not findings:
        raise ValueError(
            "The evidence bundle produced no findings."
        )

    executive_summary = " ".join(
        findings[:3]
    )

    from ai.evidence_integrity import is_partial
    if is_partial(bundle):
        from ai.scientific_safety import PARTIAL_PROFILE
        executive_summary = PARTIAL_PROFILE + " " + executive_summary

    return ResearchReport(
        title=_report_title(bundle),
        question=bundle.receipt.requested if bundle.receipt is not None else bundle.question.raw_text,
        executive_summary=executive_summary,
        methods=_methods_text(bundle),
        findings=findings,
        limitations=_limitations(bundle),
        evidence=bundle,
    )


def verify_report(report, *, required=False, export=False):
    """Rebuild deterministic report identity before publication or download."""
    from ai.evidence_integrity import verify_receipt, stop
    verify_receipt(report.evidence, required=required)
    if report.evidence.receipt is not None:
        expected = write_research_report(report.evidence)
        for field in ("title", "question", "executive_summary", "methods", "findings", "limitations"):
            if getattr(report, field) != getattr(expected, field):
                stop("Report content differs from verified evidence.")
    if export:
        from app.research_presentation import report_is_safe
        if not report_is_safe(report):
            stop("Scientific narrative safeguards prohibit this export.")


def report_to_markdown(
    report: ResearchReport,
) -> str:
    """
    Render a structured report as Markdown.
    """
    verify_report(report, export=True)
    identity = ""
    question_heading = "Research Question"
    if report.evidence.receipt is not None:
        question_heading = "You asked"
        identity = "\n## We analyzed (verified execution)\n\n" + "\n".join("- " + line for line in report.evidence.receipt.lines()) + "\n"
    finding_lines = "\n".join(
        f"- {finding}"
        for finding in report.findings
    )

    limitation_lines = "\n".join(
        f"- {limitation}"
        for limitation in report.limitations
    )

    warning_lines = ""

    if report.evidence.warnings:
        warning_lines = "\n\n## Data Warnings\n\n" + "\n".join(
            f"- {warning}"
            for warning in report.evidence.warnings
        )

    return f"""# {report.title}

## {question_heading}

{report.question}
{identity}
## Executive Summary

{report.executive_summary}

## Methods

{report.methods}

## Key Findings

{finding_lines}

## Limitations

{limitation_lines}{warning_lines}

## Analytical Provenance

This report was generated from validated CountyHealth Research Copilot
analytics. The underlying evidence bundle contains the source function,
parameters, and returned analytical dataset for each finding.
""" + documentation_citation_markdown()
