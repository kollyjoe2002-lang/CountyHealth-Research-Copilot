from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_VERSION = (PROJECT_ROOT / "VERSION").read_text(encoding="utf-8").strip()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


st.set_page_config(
    page_title="EpiCounty",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    st.title("EpiCounty")
    from ai.runtime_integrity import validate_configuration, RuntimeConfigurationError
    from ai.scientific_provenance import IHME_PROVENANCE
    from ai.citation_metadata import CITATION_HEADING, CITATION_SCOPE, current_citation
    st.caption(IHME_PROVENANCE)
    try:
        validate_configuration()
    except RuntimeConfigurationError:
        st.warning("AI Research Assistant configuration is unavailable; deterministic pages remain accessible.")

    st.markdown(
        """
        **EpiCounty** is a county-level public health research platform for
        exploring disease burden, prevalence, demographic disparities,
        rural-urban differences, and validated cross-source patterns across
        the United States.

        The platform integrates **IHME county disease-burden estimates**,
        **CDC PLACES prevalence estimates**, and **USDA Rural-Urban Continuum
        Codes (RUCC)** within a validated analytical workflow.
        """
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            label="IHME Coverage",
            value="2000-2019",
        )

    with c2:
        st.metric(
            label="CDC PLACES",
            value="Through 2023",
        )

    with c3:
        st.metric(
            label="Rurality",
            value="RUCC 2023",
        )

    st.divider()

    st.subheader("Research Capabilities")

    left, right = st.columns(2)

    with left:
        st.markdown(
            """
            **County and disease analysis**
            - County health profiles
            - Disease-burden trends
            - County rankings
            - Race, ethnicity, sex, and age disparities

            **CDC PLACES**
            - County prevalence snapshots
            - Prevalence observations by measurement year
            - County rankings
            """
        )

    with right:
        st.markdown(
            """
            **Rural Health**
            - Metropolitan vs nonmetropolitan comparisons
            - RUCC rurality analysis
            - Adjacent vs non-adjacent rural comparisons

            **PLACES + IHME**
            - County observations by source and measurement year
            - Rurality comparisons
            - Demographic disparity context
            """
        )

    st.info(
        "Use the AI Research Assistant to ask research questions, answer clarifications, or explore capabilities. Ask supported natural-language "
        "research questions. EpiCounty keeps CDC PLACES prevalence and IHME "
        "disease-burden measures distinct and does not treat descriptive "
        "cross-source associations as causal."
    )

    st.caption('Sex × age, sex × rurality and age × rurality are planned, not activated. Condition and year availability require catalog checks; RUCC 2023 is a fixed geographic lens.')

    st.divider()

    st.subheader("Available Pages")

    st.markdown(
        """
        - **County Profile**
        - **Trend Finder**
        - **Disparity Finder**
        - **Research Report / AI Research Assistant**
        - **Beta Health**
        """
    )

    st.divider()

    st.subheader(CITATION_HEADING)
    archive = current_citation()
    if archive is not None:
        st.link_button(f"DOI: {archive.doi}", archive.url)
        st.caption(f"Zenodo documentation archive · Version {archive.version} · {archive.license}")
        formats = archive.formats()
        style = st.radio(
            "Citation format", list(formats), horizontal=True,
            key="epicounty_citation_format",
        )
        st.code(formats[style], language="bibtex" if style == "BibTeX" else None)
        st.caption(CITATION_SCOPE)
    else:
        st.caption("No documentation archive citation is registered for this version.")

    st.divider()

    st.caption(
        f"EpiCounty V{APP_VERSION} · DuckDB · Streamlit · IHME · CDC PLACES · USDA RUCC"
    )

if __name__ == "__main__":
    main()
