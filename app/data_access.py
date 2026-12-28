from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_FILE = PROJECT_ROOT / "database" / "countyhealth.duckdb"


class DatabaseError(RuntimeError):
    """Raised when the CountyHealth database cannot be queried."""


def _validate_database() -> None:
    if not DB_FILE.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at: {DB_FILE}"
        )


def run_query(
    sql: str,
    parameters: list[Any] | tuple[Any, ...] | None = None,
) -> pd.DataFrame:
    """
    Execute a read-only DuckDB query and return a pandas DataFrame.

    Parameters must be supplied separately rather than interpolated into
    SQL strings.
    """
    _validate_database()

    connection = None

    try:
        connection = duckdb.connect(
            database=str(DB_FILE),
            read_only=True,
            config={"enable_external_access": "false"},
        )

        if parameters is None:
            return connection.execute(sql).fetchdf()

        return connection.execute(sql, parameters).fetchdf()

    except duckdb.Error as exc:
        raise DatabaseError(
            f"Database query failed: {exc}"
        ) from exc

    finally:
        if connection is not None:
            connection.close()


@st.cache_data(show_spinner=False)
def get_counties() -> pd.DataFrame:
    """
    Return counties available for current-county analysis.
    """
    return run_query(
        """
        SELECT
            location_id,
            location_name,
            display_name,
            fips,
            state_fips,
            county_fips,
            has_burden_estimates,
            is_rankable

        FROM analytics.vw_county_display_lookup

        WHERE is_rankable = TRUE

        ORDER BY location_name, fips
        """
    )


@st.cache_data(show_spinner=False)
def get_available_years() -> list[int]:
    """
    Return available analytical years in descending order.
    """
    result = run_query(
        """
        SELECT DISTINCT year
        FROM analytics.vw_county_rankings_display
        ORDER BY year DESC
        """
    )

    return result["year"].astype(int).tolist()


@st.cache_data(show_spinner=False)
def get_causes() -> pd.DataFrame:
    """
    Return causes included in the current ranking layer.
    """
    return run_query(
        """
        SELECT DISTINCT
            cause_id,
            cause_name

        FROM analytics.vw_county_rankings_display

        ORDER BY cause_name
        """
    )


@st.cache_data(show_spinner=False)
def get_top_causes(
    fips: str,
    year: int,
    limit: int = 10,
) -> pd.DataFrame:
    """
    Return the leading non-overlapping display-level causes
    for one county and year.

    Selected broad aggregate and nested subtype causes are
    suppressed from the default top-cause presentation, while
    explicit cause-specific analyses remain available elsewhere.

    Display ranks are recalculated after filtering so the
    presented ranking is sequential.
    """
    if limit < 1 or limit > 30:
        raise ValueError(
            "limit must be between 1 and 30"
        )

    return run_query(
        """
        WITH eligible AS (
            SELECT
                r.fips, r.year,
                r.county_display_order,
                r.cause_id,
                r.cause_name,
                r.yll_rate,
                r.lower,
                r.upper,
                r.national_county_rank,
                r.national_display_order,
                r.counties_with_estimate,
                r.burden_percentile

            FROM analytics.vw_county_rankings_display AS r

            INNER JOIN analytics.dim_cause AS c
                ON r.cause_id = c.cause_id

            WHERE r.fips = ?
              AND r.year = ?
              AND c.include_in_top_cause_ranking = TRUE
        ),

        ranked AS (
            SELECT
                fips, year,
                county_display_order,

                ROW_NUMBER() OVER (
                    ORDER BY
                        yll_rate DESC,
                        cause_name,
                        cause_id
                ) AS county_cause_rank,

                cause_id,
                cause_name,
                yll_rate,
                lower,
                upper,
                national_county_rank,
                national_display_order,
                counties_with_estimate,
                burden_percentile

            FROM eligible
        )

        SELECT
            fips, year,
            county_display_order,
            county_cause_rank,
            cause_id,
            cause_name,
            yll_rate,
            lower,
            upper,
            national_county_rank,
            national_display_order,
            counties_with_estimate,
            burden_percentile

        FROM ranked

        ORDER BY county_cause_rank

        LIMIT ?
        """,
        [
            fips,
            year,
            limit,
        ],
    )


@st.cache_data(show_spinner=False)
def get_cause_trend(
    fips: str,
    cause_id: int,
) -> pd.DataFrame:
    """
    Return the complete annual trend for a county and cause.
    """
    return run_query(
        """
        SELECT
            fips, year,
            cause_id,
            cause_name,
            yll_rate,
            lower,
            upper,
            county_cause_rank,
            national_county_rank,
            national_display_order,
            counties_with_estimate,
            burden_percentile

        FROM analytics.vw_county_rankings_display

        WHERE fips = ?
          AND cause_id = ?

        ORDER BY year
        """,
        [fips, cause_id],
    )


@st.cache_data(show_spinner=False)
def get_county_cause_record(
    fips: str,
    year: int,
    cause_id: int,
) -> pd.DataFrame:
    """
    Return one county-year-cause observation.
    """
    # Read the original row alongside the materialized estimate.  The raw
    # basis mirrors the warehouse summary definition; never match by value
    # alone, and never collapse duplicate source rows with MAX/DISTINCT.
    return run_query(
        """
        WITH selected AS (
            SELECT location_id, location_name, fips, year, cause_id,
                   cause_name, yll_rate, lower, upper, county_cause_rank,
                   national_county_rank, national_display_order,
                   counties_with_estimate, burden_percentile
            FROM analytics.vw_county_rankings_display
            WHERE fips = ? AND year = ? AND cause_id = ?
        ), raw AS (
            SELECT *
            FROM ihme.burden
            WHERE fips = ? AND year = ? AND cause_id = ?
              AND sex_name = 'Both' AND race_name = 'Total'
              AND age_name = '20 plus, age standardized'
              AND measure_name = 'YLLs (Years of Life Lost)'
              AND metric_name = 'Rate'
        )
        SELECT s.*,
               b.source_file AS scientific_source_file,
               b.location_id AS scientific_location_id,
               b.cause_name AS scientific_cause_name,
               b.sex_name AS scientific_sex_name,
               b.race_name AS scientific_race_name,
               b.age_group_id AS scientific_age_group_id,
               b.age_name AS scientific_age_name,
               b.measure_id AS scientific_measure_id,
               b.measure_name AS scientific_measure_name,
               b.metric_id AS scientific_metric_id,
               b.metric_name AS scientific_metric_name,
               b.val AS scientific_value,
               b.lower AS scientific_lower,
               b.upper AS scientific_upper
        FROM selected s
        LEFT JOIN raw b ON b.location_id = s.location_id
          AND b.fips = s.fips AND b.year = s.year AND b.cause_id = s.cause_id
        """,
        [fips, year, cause_id, fips, year, cause_id],
    )


@st.cache_data(show_spinner=False)
def get_long_term_change(
    fips: str,
) -> pd.DataFrame:
    """
    Return cause-specific change between 2000 and 2019.
    """
    return run_query(
        """
        SELECT
            fips, cause_id,
            cause_name,
            yll_rate_2000,
            yll_rate_2019,
            absolute_change_2000_2019,
            percent_change_2000_2019,
            trend_direction

        FROM analytics.vw_current_county_cause_change_2000_2019

        WHERE fips = ?

        ORDER BY percent_change_2000_2019 DESC NULLS LAST
        """,
        [fips],
    )


@st.cache_data(show_spinner=False)
def get_bmi_summary(
    fips: str,
    year: int,
) -> pd.DataFrame:
    """
    Return all available BMI indicators for one county and year.

    SELECT * is temporary because the exact BMI summary columns should
    be inspected before the County Profile interface formats them.
    """
    return run_query(
        """
        SELECT *
        FROM analytics.vw_county_bmi_summary
        WHERE fips = ?
          AND year = ?
        """,
        [fips, year],
    )


@st.cache_data(show_spinner=False)
def get_county_status(fips: str) -> pd.DataFrame:
    """
    Return geography and analytical status for one source FIPS code.
    """
    return run_query(
        """
        SELECT
            source_location_id,
            source_location_name,
            source_fips,
            canonical_location_id,
            canonical_location_name,
            canonical_fips,
            county_status,
            has_burden_estimates,
            is_rankable,
            include_in_current_county_selector,
            display_name

        FROM analytics.dim_county_status

        WHERE source_fips = ?
        """,
        [fips],
    )


def clear_data_cache() -> None:
    """
    Clear cached query results after rebuilding database objects.
    """
    st.cache_data.clear()

# ============================================================================
# DISPARITY FINDER
# ============================================================================

DISPARITY_DIMENSIONS = {
    "Race / ethnicity": {
        "id_column": "race_id",
        "name_column": "race_name",
        "fixed_filters": {
            "sex_id": 3,         # Both sexes
            "age_group_id": 38,  # Age 20+, age standardized
        },
    },
    "Sex": {
        "id_column": "sex_id",
        "name_column": "sex_name",
        "fixed_filters": {
            "race_id": 1,        # Total population
            "age_group_id": 38,  # Age 20+, age standardized
        },
    },
    "Age group": {
        "id_column": "age_group_id",
        "name_column": "age_name",
        "fixed_filters": {
            "race_id": 1,  # Total population
            "sex_id": 3,   # Both sexes
        },
    },
}


@st.cache_data(show_spinner=False)
def get_disparity_causes() -> pd.DataFrame:
    """
    Return all causes available for disparity analysis.

    The burden table supplies YLL rate records; risk attribution and unit scale
    remain unknown until dataset/import provenance verifies them.
    """
    sql = """
        SELECT DISTINCT
            cause_id,
            cause_name
        FROM ihme.burden
        WHERE cause_id IS NOT NULL
          AND cause_name IS NOT NULL
          AND measure_id = 4
          AND metric_id = 3
        ORDER BY cause_name
    """

    return run_query(sql)


@st.cache_data(show_spinner=False)
def get_disparity_years() -> list[int]:
    """
    Return available burden years in descending order.
    """
    sql = """
        SELECT DISTINCT
            year
        FROM ihme.burden
        WHERE year IS NOT NULL
          AND measure_id = 4
          AND metric_id = 3
        ORDER BY year DESC
    """

    dataframe = run_query(sql)

    if dataframe.empty:
        return []

    return dataframe["year"].astype(int).tolist()


@st.cache_data(show_spinner=False)
def get_disparity_groups(
    dimension: str,
) -> pd.DataFrame:
    """
    Return valid demographic groups for a selected comparison dimension.

    The total population category is excluded from race/ethnicity
    comparisons because it overlaps with every race/ethnicity subgroup.
    """
    if dimension not in DISPARITY_DIMENSIONS:
        raise ValueError(
            f"Unsupported disparity dimension: {dimension}"
        )

    definition = DISPARITY_DIMENSIONS[dimension]

    id_column = definition["id_column"]
    name_column = definition["name_column"]

    additional_condition = ""

    if dimension == "Race / ethnicity":
        additional_condition = "AND race_id <> 1"

    sql = f"""
        SELECT DISTINCT
            {id_column} AS group_id,
            {name_column} AS group_name
        FROM ihme.burden
        WHERE {id_column} IS NOT NULL
          AND {name_column} IS NOT NULL
          AND measure_id = 4
          AND metric_id = 3
          {additional_condition}
        ORDER BY group_id
    """

    return run_query(sql)

@st.cache_data(show_spinner=False)
def get_county_disparity_ranking(
    cause_id: int,
    year: int,
    dimension: str,
    group_a_id: int,
    group_b_id: int,
) -> pd.DataFrame:
    """
    Compare two demographic groups across current U.S. counties.

    The signed gap is calculated as:

        Group A YLL rate - Group B YLL rate

    Only current counties in analytics.vw_current_county_lookup are
    included. Historical aliases, state-level rows, national rows, and
    counties without current analytical eligibility are excluded.

    Only counties with non-null estimates for both groups are returned.
    """
    if dimension not in DISPARITY_DIMENSIONS:
        raise ValueError(
            f"Unsupported disparity dimension: {dimension}"
        )

    if int(group_a_id) == int(group_b_id):
        raise ValueError(
            "Group A and Group B must be different."
        )

    definition = DISPARITY_DIMENSIONS[dimension]

    id_column = definition["id_column"]
    fixed_filters = definition["fixed_filters"]

    fixed_conditions: list[str] = []
    fixed_parameters: list[int] = []

    for column, value in fixed_filters.items():
        fixed_conditions.append(
            f"b.{column} = ?"
        )
        fixed_parameters.append(
            int(value)
        )

    fixed_where = "\n              AND ".join(
        fixed_conditions
    )

    sql = f"""
        WITH county_values AS (
            SELECT
                g.fips,
                g.location_name, b.cause_id, b.year,
                MAX(CASE WHEN b.{id_column} = ? THEN b.{id_column} END) AS group_a_id,
                MAX(CASE WHEN b.{id_column} = ? THEN b.{id_column} END) AS group_b_id,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.val
                    END
                ) AS group_a_value,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.lower
                    END
                ) AS group_a_lower,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.upper
                    END
                ) AS group_a_upper,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.val
                    END
                ) AS group_b_value,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.lower
                    END
                ) AS group_b_lower,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.upper
                    END
                ) AS group_b_upper

            FROM ihme.burden AS b

            INNER JOIN analytics.vw_current_county_lookup AS g
                ON CAST(b.fips AS VARCHAR) = g.fips

            WHERE b.measure_id = 4
              AND b.metric_id = 3
              AND b.cause_id = ?
              AND b.year = ?
              AND {fixed_where}
              AND b.{id_column} IN (?, ?)
              AND b.val IS NOT NULL

            GROUP BY
                g.fips,
                g.location_name, b.cause_id, b.year
        )

        SELECT
            fips,
            location_name, cause_id, year, group_a_id, group_b_id,

            group_a_value,
            group_a_lower,
            group_a_upper,

            group_b_value,
            group_b_lower,
            group_b_upper,

            group_a_value - group_b_value
                AS absolute_gap,

            ABS(group_a_value - group_b_value)
                AS absolute_gap_magnitude,

            CASE
                WHEN group_b_value IS NULL
                  OR group_b_value = 0
                THEN NULL

                ELSE (
                    (
                        group_a_value - group_b_value
                    ) / group_b_value
                ) * 100
            END AS relative_gap_percent

        FROM county_values

        WHERE group_a_value IS NOT NULL
          AND group_b_value IS NOT NULL

        ORDER BY
            absolute_gap DESC,
            location_name
    """

    parameters: list[Any] = [
        int(group_a_id), int(group_b_id),
        int(group_a_id),
        int(group_a_id),
        int(group_a_id),

        int(group_b_id),
        int(group_b_id),
        int(group_b_id),

        int(cause_id),
        int(year),

        *fixed_parameters,

        int(group_a_id),
        int(group_b_id),
    ]

    return run_query(
        sql,
        parameters,
    )


@st.cache_data(show_spinner=False)
def get_county_disparity_trend(
    fips: str,
    cause_id: int,
    dimension: str,
    group_a_id: int,
    group_b_id: int,
) -> pd.DataFrame:
    """
    Return an annual disparity trend for one current U.S. county.

    The county must exist in analytics.vw_current_county_lookup.
    Historical aliases, state rows, national rows, and non-current
    geographies are excluded.
    """
    if dimension not in DISPARITY_DIMENSIONS:
        raise ValueError(
            f"Unsupported disparity dimension: {dimension}"
        )

    if int(group_a_id) == int(group_b_id):
        raise ValueError(
            "Group A and Group B must be different."
        )

    definition = DISPARITY_DIMENSIONS[dimension]

    id_column = definition["id_column"]
    fixed_filters = definition["fixed_filters"]

    fixed_conditions: list[str] = []
    fixed_parameters: list[int] = []

    for column, value in fixed_filters.items():
        fixed_conditions.append(
            f"b.{column} = ?"
        )
        fixed_parameters.append(
            int(value)
        )

    fixed_where = "\n              AND ".join(
        fixed_conditions
    )

    normalized_fips = str(fips).zfill(5)

    sql = f"""
        WITH annual_values AS (
            SELECT
                b.year,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.val
                    END
                ) AS group_a_value,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.lower
                    END
                ) AS group_a_lower,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.upper
                    END
                ) AS group_a_upper,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.val
                    END
                ) AS group_b_value,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.lower
                    END
                ) AS group_b_lower,

                MAX(
                    CASE
                        WHEN b.{id_column} = ?
                        THEN b.upper
                    END
                ) AS group_b_upper

            FROM ihme.burden AS b

            INNER JOIN analytics.vw_current_county_lookup AS g
                ON CAST(b.fips AS VARCHAR) = g.fips

            WHERE b.measure_id = 4
              AND b.metric_id = 3
              AND b.cause_id = ?
              AND g.fips = ?
              AND {fixed_where}
              AND b.{id_column} IN (?, ?)
              AND b.val IS NOT NULL

            GROUP BY
                b.year
        )

        SELECT
            year,

            group_a_value,
            group_a_lower,
            group_a_upper,

            group_b_value,
            group_b_lower,
            group_b_upper,

            group_a_value - group_b_value
                AS absolute_gap,

            ABS(group_a_value - group_b_value)
                AS absolute_gap_magnitude,

            CASE
                WHEN group_b_value IS NULL
                  OR group_b_value = 0
                THEN NULL

                ELSE (
                    (
                        group_a_value - group_b_value
                    ) / group_b_value
                ) * 100
            END AS relative_gap_percent

        FROM annual_values

        WHERE group_a_value IS NOT NULL
          AND group_b_value IS NOT NULL

        ORDER BY year
    """

    parameters: list[Any] = [
        int(group_a_id),
        int(group_a_id),
        int(group_a_id),

        int(group_b_id),
        int(group_b_id),
        int(group_b_id),

        int(cause_id),
        normalized_fips,

        *fixed_parameters,

        int(group_a_id),
        int(group_b_id),
    ]

    return run_query(
        sql,
        parameters,
    )
@st.cache_data(show_spinner=False)
def get_county_ranking(
    cause_id: int,
    year: int,
    limit: int | None = None,
) -> pd.DataFrame:
    """
    Return current-county national rankings for one cause and year.

    Only current counties from the harmonized geography layer are
    included. Historical aliases, unavailable counties, state rows,
    and national rows are excluded.
    """
    sql = """
        SELECT
            national_display_order,
            national_county_rank,
            fips,
            location_name,
            cause_id,
            cause_name,
            year,
            yll_rate,
            lower,
            upper,
            counties_with_estimate,
            burden_percentile
        FROM analytics.vw_current_county_cause_rankings
        WHERE cause_id = ?
          AND year = ?
        ORDER BY national_display_order
    """

    parameters: list[Any] = [
        int(cause_id),
        int(year),
    ]

    dataframe = run_query(
        sql,
        parameters,
    )

    if limit is not None:
        limit_value = int(limit)

        if limit_value <= 0:
            raise ValueError(
                "limit must be greater than zero."
            )

        dataframe = dataframe.head(
            limit_value
        ).copy()

    return dataframe


@st.cache_data(show_spinner=False)
def get_places_county_snapshot(
    fips: str,
    release_year: int,
) -> pd.DataFrame:
    """
    Return all CDC PLACES measures for one county and release.

    PLACES release year and underlying BRFSS measurement year are
    preserved separately. Estimates remain distinct from IHME burden
    metrics.
    """
    if len(str(fips)) != 5 or not str(fips).isdigit():
        raise ValueError(
            "fips must be a five-digit county FIPS code"
        )

    if release_year < 2020 or release_year > 2025:
        raise ValueError(
            "release_year must be between 2020 and 2025"
        )

    return run_query(
        """
        SELECT
            e.geoid AS fips,
            e.geography_name,
            e.state_abbr,
            e.state_name,
            e.release_year,
            e.measurement_year,
            e.measure_id,
            m.canonical_name AS measure_name,
            m.category,
            m.frequency,
            m.unit,
            v.measure_definition,
            v.data_source,
            e.total_population,
            e.total_pop_18plus,
            e.crude_prevalence,
            e.crude_ci_lower,
            e.crude_ci_upper,
            e.age_adjusted_prevalence,
            e.age_adjusted_ci_lower,
            e.age_adjusted_ci_upper,
            e.carry_forward,
            e.missing_reason,
            'CDC PLACES' AS dataset

        FROM places.estimates AS e

        INNER JOIN places.measures AS m
            ON e.measure_id = m.measure_id

        INNER JOIN places.measure_versions AS v
            ON e.release_year = v.release_year
           AND e.measure_id = v.measure_id

        WHERE e.geography_level = 'county'
          AND e.geoid = ?
          AND e.release_year = ?

        ORDER BY e.measure_id
        """,
        [
            str(fips),
            int(release_year),
        ],
    )


@st.cache_data(show_spinner=False)
def get_places_county_measure_trend(
    fips: str,
    measure_id: str,
) -> pd.DataFrame:
    """
    Return the PLACES history for one county and measure.

    The analytical time axis is the underlying BRFSS measurement year.
    Release year is retained separately for provenance. Carry-forward
    observations remain visible and are not treated as independent new
    measurement years.
    """
    normalized_fips = str(fips).strip()
    normalized_measure_id = str(measure_id).strip().upper()

    if len(normalized_fips) != 5 or not normalized_fips.isdigit():
        raise ValueError(
            "fips must be a five-digit county FIPS code"
        )

    if not normalized_measure_id:
        raise ValueError(
            "measure_id cannot be blank"
        )

    return run_query(
        """
        SELECT
            e.geoid AS fips,
            e.geography_name,
            e.state_abbr,
            e.state_name,
            e.release_year,
            e.measurement_year,
            e.measure_id,
            m.canonical_name AS measure_name,
            m.category,
            m.frequency,
            m.unit,
            v.measure_definition,
            v.data_source,
            e.crude_prevalence,
            e.crude_ci_lower,
            e.crude_ci_upper,
            e.age_adjusted_prevalence,
            e.age_adjusted_ci_lower,
            e.age_adjusted_ci_upper,
            e.carry_forward,
            e.missing_reason,
            'CDC PLACES' AS dataset

        FROM places.estimates AS e

        INNER JOIN places.measures AS m
            ON e.measure_id = m.measure_id

        INNER JOIN places.measure_versions AS v
            ON e.release_year = v.release_year
           AND e.measure_id = v.measure_id

        WHERE e.geography_level = 'county'
          AND e.geoid = ?
          AND e.measure_id = ?

        ORDER BY
            e.measurement_year,
            e.release_year
        """,
        [
            normalized_fips,
            normalized_measure_id,
        ],
    )


@st.cache_data(show_spinner=False)
def get_places_county_measure_ranking(
    measure_id: str,
    measurement_year: int,
    limit: int | None = None,
) -> pd.DataFrame:
    """
    Rank counties nationally for one CDC PLACES measure and
    underlying BRFSS measurement year.

    Rankings use age-adjusted prevalence. Release year is retained
    separately for provenance.
    """
    normalized_measure_id = str(measure_id).strip().upper()

    if not normalized_measure_id:
        raise ValueError(
            "measure_id cannot be blank"
        )

    year_value = int(measurement_year)

    if year_value < 2017 or year_value > 2023:
        raise ValueError(
            "measurement_year must be between 2017 and 2023"
        )

    sql = """
        WITH eligible AS (
            SELECT
                e.geoid AS fips,
                e.geography_name,
                e.state_abbr,
                e.state_name,
                e.release_year,
                e.measurement_year,
                e.measure_id,
                m.canonical_name AS measure_name,
                m.category,
                m.frequency,
                m.unit,
                e.crude_prevalence,
                e.crude_ci_lower,
                e.crude_ci_upper,
                e.age_adjusted_prevalence,
                e.age_adjusted_ci_lower,
                e.age_adjusted_ci_upper,
                e.carry_forward,
                e.missing_reason

            FROM places.estimates AS e

            INNER JOIN places.measures AS m
                ON e.measure_id = m.measure_id

WHERE e.geography_level = 'county'
AND e.measure_id = ?
  AND e.measurement_year = ?
  AND e.carry_forward = FALSE
  AND e.age_adjusted_prevalence IS NOT NULL
        ),

        ranked AS (
            SELECT
                ROW_NUMBER() OVER (
                    ORDER BY
                        age_adjusted_prevalence DESC,
                        geography_name,
                        fips
                ) AS national_rank,

                COUNT(*) OVER ()
                    AS counties_with_estimate,

                *

            FROM eligible
        )

        SELECT
            national_rank,
            counties_with_estimate,
            fips,
            geography_name,
            state_abbr,
            state_name,
            release_year,
            measurement_year,
            measure_id,
            measure_name,
            category,
            frequency,
            unit,
            crude_prevalence,
            crude_ci_lower,
            crude_ci_upper,
            age_adjusted_prevalence,
            age_adjusted_ci_lower,
            age_adjusted_ci_upper,
            carry_forward,
            missing_reason,
            'CDC PLACES' AS dataset

        FROM ranked

        ORDER BY national_rank
    """

    dataframe = run_query(
        sql,
        [
            normalized_measure_id,
            year_value,
        ],
    )

    if limit is not None:
        limit_value = int(limit)

        if limit_value <= 0:
            raise ValueError(
                "limit must be greater than zero."
            )

        dataframe = dataframe.head(
            limit_value
        ).copy()

    return dataframe

@st.cache_data(show_spinner=False)
def get_places_rural_metro_comparison(
    measure_id: str,
    measurement_year: int,
) -> pd.DataFrame:
    """
    Compare canonical county-level CDC PLACES estimates between
    Metro and Nonmetro counties using USDA RUCC 2023.

    Analytical time is the underlying BRFSS measurement year.
    Carry-forward PLACES rows are excluded so each county contributes
    at most one canonical observation for the requested measurement year.

    Counties without a RUCC classification are excluded from the grouped
    comparison rather than assigned a rurality category.
    """

    measure_id = str(measure_id).strip().upper()

    if not measure_id:
        raise ValueError("measure_id must not be blank.")

    if not isinstance(measurement_year, int):
        raise ValueError("measurement_year must be an integer.")

    if measurement_year < 2017 or measurement_year > 2023:
        raise ValueError(
            "measurement_year must be between 2017 and 2023."
        )

    sql = """
        WITH canonical AS (
            SELECT
                e.geoid AS fips,
                e.geography_name,
                e.state_abbr,
                e.state_name,
                e.release_year,
                e.measurement_year,
                e.measure_id,
                m.canonical_name AS measure_name,
                m.category,
                m.unit,
                e.age_adjusted_prevalence,
                e.age_adjusted_ci_lower,
                e.age_adjusted_ci_upper
            FROM places.estimates AS e
            INNER JOIN places.measures AS m
                ON m.measure_id = e.measure_id
            WHERE e.geography_level = 'county'
              AND e.measure_id = ?
              AND e.measurement_year = ?
              AND e.carry_forward = FALSE
              AND e.age_adjusted_prevalence IS NOT NULL
        ),
        classified AS (
            SELECT
                c.*,
                r.rucc_code,
                r.metro_status,
                r.adjacency_status
            FROM canonical AS c
            INNER JOIN geography.rucc_2023 AS r
                ON r.fips = c.fips
            WHERE r.rucc_code IS NOT NULL
              AND r.metro_status IN ('Metro', 'Nonmetro')
        )
        SELECT
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            metro_status,
            COUNT(*) AS counties_with_estimate,
            AVG(age_adjusted_prevalence) AS mean_prevalence,
            MEDIAN(age_adjusted_prevalence) AS median_prevalence,
            MIN(age_adjusted_prevalence) AS minimum_prevalence,
            MAX(age_adjusted_prevalence) AS maximum_prevalence,
            'CDC PLACES + USDA RUCC 2023' AS dataset
        FROM classified
        GROUP BY
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            metro_status
        ORDER BY
            CASE metro_status
                WHEN 'Metro' THEN 1
                WHEN 'Nonmetro' THEN 2
                ELSE 3
            END
    """

    return run_query(
        sql,
        [measure_id, measurement_year],
    )

@st.cache_data(show_spinner=False)
def get_places_rucc_comparison(
    measure_id: str,
    measurement_year: int,
) -> pd.DataFrame:
    """
    Compare canonical county-level CDC PLACES estimates across
    USDA RUCC 2023 codes 1 through 9.

    Analytical time is the underlying BRFSS measurement year.
    Carry-forward PLACES rows are excluded so each county contributes
    at most one canonical observation for the requested measurement year.
    """

    measure_id = str(measure_id).strip().upper()

    if not measure_id:
        raise ValueError("measure_id must not be blank.")

    if not isinstance(measurement_year, int):
        raise ValueError("measurement_year must be an integer.")

    if measurement_year < 2017 or measurement_year > 2023:
        raise ValueError(
            "measurement_year must be between 2017 and 2023."
        )

    sql = """
        WITH canonical AS (
            SELECT
                e.geoid AS fips,
                e.measurement_year,
                e.measure_id,
                m.canonical_name AS measure_name,
                m.category,
                m.unit,
                e.age_adjusted_prevalence
            FROM places.estimates AS e
            INNER JOIN places.measures AS m
                ON m.measure_id = e.measure_id
            WHERE e.geography_level = 'county'
              AND e.measure_id = ?
              AND e.measurement_year = ?
              AND e.carry_forward = FALSE
              AND e.age_adjusted_prevalence IS NOT NULL
        ),
        classified AS (
            SELECT
                c.*,
                r.rucc_code,
                r.rucc_description,
                r.metro_status,
                r.adjacency_status
            FROM canonical AS c
            INNER JOIN geography.rucc_2023 AS r
                ON r.fips = c.fips
            WHERE r.rucc_code BETWEEN 1 AND 9
        )
        SELECT
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            rucc_code,
            rucc_description,
            metro_status,
            adjacency_status,
            COUNT(*) AS counties_with_estimate,
            AVG(age_adjusted_prevalence) AS mean_prevalence,
            MEDIAN(age_adjusted_prevalence) AS median_prevalence,
            MIN(age_adjusted_prevalence) AS minimum_prevalence,
            MAX(age_adjusted_prevalence) AS maximum_prevalence,
            'CDC PLACES + USDA RUCC 2023' AS dataset
        FROM classified
        GROUP BY
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            rucc_code,
            rucc_description,
            metro_status,
            adjacency_status
        ORDER BY rucc_code
    """

    return run_query(
        sql,
        [measure_id, measurement_year],
    )

@st.cache_data(show_spinner=False)
def get_places_rucc_adjacent_comparison(
    measure_id: str,
    measurement_year: int,
) -> pd.DataFrame:
    """
    Compare canonical CDC PLACES county estimates across three
    rurality groups:

    - Metro
    - Nonmetro adjacent to metro
    - Nonmetro not adjacent to metro

    Carry-forward PLACES rows are excluded so measurement-year
    analyses use only canonical observations.
    """

    measure_id = str(measure_id).strip().upper()

    if not measure_id:
        raise ValueError("measure_id must not be blank.")

    if not isinstance(measurement_year, int):
        raise ValueError("measurement_year must be an integer.")

    if measurement_year < 2017 or measurement_year > 2023:
        raise ValueError(
            "measurement_year must be between 2017 and 2023."
        )

    sql = """
        WITH canonical AS (
            SELECT
                e.geoid AS fips,
                e.measurement_year,
                e.measure_id,
                m.canonical_name AS measure_name,
                m.category,
                m.unit,
                e.age_adjusted_prevalence
            FROM places.estimates AS e
            INNER JOIN places.measures AS m
                ON m.measure_id = e.measure_id
            WHERE e.geography_level = 'county'
              AND e.measure_id = ?
              AND e.measurement_year = ?
              AND e.carry_forward = FALSE
              AND e.age_adjusted_prevalence IS NOT NULL
        ),
        classified AS (
            SELECT
                c.*,
                CASE
                    WHEN r.rucc_code BETWEEN 1 AND 3
                        THEN 'Metro'
                    WHEN r.rucc_code IN (4, 6, 8)
                        THEN 'Nonmetro adjacent'
                    WHEN r.rucc_code IN (5, 7, 9)
                        THEN 'Nonmetro not adjacent'
                    ELSE NULL
                END AS rurality_group
            FROM canonical AS c
            INNER JOIN geography.rucc_2023 AS r
                ON r.fips = c.fips
            WHERE r.rucc_code BETWEEN 1 AND 9
        )
        SELECT
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            rurality_group,
            COUNT(*) AS counties_with_estimate,
            AVG(age_adjusted_prevalence) AS mean_prevalence,
            MEDIAN(age_adjusted_prevalence) AS median_prevalence,
            MIN(age_adjusted_prevalence) AS minimum_prevalence,
            MAX(age_adjusted_prevalence) AS maximum_prevalence,
            'CDC PLACES + USDA RUCC 2023' AS dataset
        FROM classified
        WHERE rurality_group IS NOT NULL
        GROUP BY
            measure_id,
            measure_name,
            category,
            unit,
            measurement_year,
            rurality_group
        ORDER BY
            CASE rurality_group
                WHEN 'Metro' THEN 1
                WHEN 'Nonmetro adjacent' THEN 2
                WHEN 'Nonmetro not adjacent' THEN 3
                ELSE 4
            END
    """

    return run_query(
        sql,
        [measure_id, measurement_year],
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_county_context(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Build a county-level analytical bridge between CDC PLACES
    prevalence estimates and IHME YLL rates.

    PLACES observations use canonical measurement-year rows only
    (carry_forward = FALSE).

    IHME observations use:
      - YLLs (measure_id = 4)
      - Rate (metric_id = 3)
      - Both sexes (sex_id = 3)
      - Total race (race_id = 1)
      - Age 20+, age standardized (age_group_id = 38)

    The two evidence systems remain explicitly labeled and are joined
    only by county FIPS. No causal relationship is implied.
    """

    places_measure_id = str(places_measure_id).strip().upper()

    if not places_measure_id:
        raise ValueError("places_measure_id must not be blank.")

    if not isinstance(places_measurement_year, int):
        raise ValueError(
            "places_measurement_year must be an integer."
        )

    if not isinstance(ihme_cause_id, int):
        raise ValueError("ihme_cause_id must be an integer.")

    if not isinstance(ihme_year, int):
        raise ValueError("ihme_year must be an integer.")

    if places_measurement_year < 2017 or places_measurement_year > 2023:
        raise ValueError(
            "places_measurement_year must be between 2017 and 2023."
        )

    if ihme_year < 2000 or ihme_year > 2019:
        raise ValueError(
            "ihme_year must be between 2000 and 2019."
        )

    sql = """
        WITH places_context AS (
            SELECT
                e.geoid AS fips,
                e.measure_id AS places_measure_id,
                m.canonical_name AS places_measure_name,
                m.unit AS places_unit,
                e.measurement_year AS places_measurement_year,
                e.age_adjusted_prevalence AS places_age_adjusted_prevalence,
                e.age_adjusted_ci_lower AS places_lower,
                e.age_adjusted_ci_upper AS places_upper
            FROM places.estimates AS e
            INNER JOIN places.measures AS m
                ON m.measure_id = e.measure_id
            WHERE e.geography_level = 'county'
              AND e.measure_id = ?
              AND e.measurement_year = ?
              AND e.carry_forward = FALSE
              AND e.age_adjusted_prevalence IS NOT NULL
        ),
        ihme_context AS (
            SELECT
                fips,
                location_name AS ihme_location_name,
                cause_id AS ihme_cause_id,
                cause_name AS ihme_cause_name,
                year AS ihme_year,
                measure_name AS ihme_measure_name,
                metric_name AS ihme_metric_name,
                age_name AS ihme_age_name,
                sex_name AS ihme_sex_name,
                race_name AS ihme_race_name,
                val AS ihme_yll_rate,
                lower AS ihme_lower,
                upper AS ihme_upper
            FROM ihme.burden
            WHERE cause_id = ?
              AND year = ?
              AND measure_id = 4
              AND metric_id = 3
              AND sex_id = 3
              AND race_id = 1
              AND age_group_id = 38
              AND val IS NOT NULL
        )
        SELECT
            p.fips,

            p.places_measure_id,
            p.places_measure_name,
            p.places_unit,
            p.places_measurement_year,
            p.places_age_adjusted_prevalence,
            p.places_lower,
            p.places_upper,

            i.ihme_location_name,
            i.ihme_cause_id,
            i.ihme_cause_name,
            i.ihme_year,
            i.ihme_measure_name,
            i.ihme_metric_name,
            i.ihme_age_name,
            i.ihme_sex_name,
            i.ihme_race_name,
            i.ihme_yll_rate,
            i.ihme_lower,
            i.ihme_upper,

            r.rucc_code,
            r.source_year AS rucc_source_year,
            r.metro_status,
            r.adjacency_status,

            'CDC PLACES' AS places_source,
            'IHME' AS ihme_source,
            'USDA RUCC 2023' AS rurality_source

        FROM places_context AS p
        INNER JOIN ihme_context AS i
            ON i.fips = p.fips
        LEFT JOIN geography.rucc_2023 AS r
            ON r.fips = p.fips
        ORDER BY p.fips
    """

    return run_query(
        sql,
        [
            places_measure_id,
            places_measurement_year,
            ihme_cause_id,
            ihme_year,
        ],
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_rurality_comparison(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Summarize matched CDC PLACES prevalence and IHME YLL-rate evidence
    across three USDA RUCC rurality groups:

    - Metro
    - Nonmetro adjacent
    - Nonmetro not adjacent

    The underlying county-level bridge preserves the two evidence systems
    separately and uses canonical PLACES measurement-year observations.
    """

    df = get_places_ihme_county_context(
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    )

    from ai.evidence_integrity import require_values, unique
    identities = {"places_measure_id": places_measure_id.upper(), "places_measurement_year": places_measurement_year,
                  "ihme_cause_id": ihme_cause_id, "ihme_year": ihme_year}
    require_values(df, identities)
    unique(df, ("fips",))
    df = df[df["rucc_code"].notna()].copy()
    require_values(df, {"rucc_source_year": 2023})
    identities["rucc_source_year"] = 2023

    def classify_rucc(code):
        code = int(code)

        if 1 <= code <= 3:
            return "Metro"
        if code in (4, 6, 8):
            return "Nonmetro adjacent"
        if code in (5, 7, 9):
            return "Nonmetro not adjacent"

        return None

    df["rurality_group"] = df["rucc_code"].map(classify_rucc)

    df = df[df["rurality_group"].notna()].copy()

    summary = (
        df.groupby(
            ["rurality_group", *identities],
            observed=True,
        )
        .agg(
            counties=("fips", "nunique"),
            mean_places_prevalence=(
                "places_age_adjusted_prevalence",
                "mean",
            ),
            median_places_prevalence=(
                "places_age_adjusted_prevalence",
                "median",
            ),
            mean_ihme_yll_rate=(
                "ihme_yll_rate",
                "mean",
            ),
            median_ihme_yll_rate=(
                "ihme_yll_rate",
                "median",
            ),
        )
        .reset_index()
    )

    order = {
        "Metro": 1,
        "Nonmetro adjacent": 2,
        "Nonmetro not adjacent": 3,
    }

    summary["_order"] = summary["rurality_group"].map(order)

    summary = (
        summary.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    summary["dataset"] = "CDC PLACES + IHME + USDA RUCC 2023"

    return summary

@st.cache_data(show_spinner=False)
def get_places_ihme_positive_deviance(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    rurality_group: str | None = None,
    limit: int = 25,
    exclude_high_leverage: bool = False,
) -> pd.DataFrame:
    """
    Identify counties with lower or higher IHME YLL burden than expected
    from CDC PLACES prevalence using a simple linear relationship.

    residual = observed_yll_rate - expected_yll_rate

    Negative residual:
        lower YLL burden than expected given prevalence.

    Positive residual:
        higher YLL burden than expected given prevalence.

    This is descriptive and does not imply causation.
    """

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")

    df = get_places_ihme_county_context(
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    df = df[
        df["places_age_adjusted_prevalence"].notna()
        & df["ihme_yll_rate"].notna()
    ].copy()

    def classify_rucc(code):
        if pd.isna(code):
            return None

        code = int(code)

        if 1 <= code <= 3:
            return "Metro"
        if code in (4, 6, 8):
            return "Nonmetro adjacent"
        if code in (5, 7, 9):
            return "Nonmetro not adjacent"

        return None

    df["rurality_group"] = df["rucc_code"].map(classify_rucc)

    if rurality_group is not None:
        allowed = {
            "Metro",
            "Nonmetro adjacent",
            "Nonmetro not adjacent",
        }

        if rurality_group not in allowed:
            raise ValueError(
                "rurality_group must be one of: "
                "Metro, Nonmetro adjacent, "
                "Nonmetro not adjacent."
            )

        df = df[df["rurality_group"] == rurality_group].copy()

    if len(df) < 2:
        raise ValueError(
            "At least two matched counties are required."
        )

    x = df["places_age_adjusted_prevalence"].astype(float)
    y = df["ihme_yll_rate"].astype(float)

    x_mean = x.mean()
    y_mean = y.mean()

    denominator = ((x - x_mean) ** 2).sum()

    if denominator == 0:
        raise ValueError(
            "PLACES prevalence has no variation."
        )

    slope = (
        ((x - x_mean) * (y - y_mean)).sum()
        / denominator
    )

    intercept = y_mean - slope * x_mean

    df["expected_ihme_yll_rate"] = (
        intercept
        + slope * df["places_age_adjusted_prevalence"]
    )

    df["yll_residual"] = (
        df["ihme_yll_rate"]
        - df["expected_ihme_yll_rate"]
    )
    residual_sd = df["yll_residual"].std(ddof=1)

    if residual_sd == 0:
        raise ValueError(
            "Residual variation is zero; standardized residuals cannot be computed."
        )

    df["standardized_residual"] = (
        df["yll_residual"] / residual_sd
    )

    df["deviance_direction"] = df["yll_residual"].apply(
        lambda value: (
            "Lower burden than expected"
            if value < 0
            else "Higher burden than expected"
        )
    )

    n = len(df)
    parameter_count = 2

    df["leverage"] = (
        (1.0 / n)
        + (
            (x - x_mean) ** 2
            / denominator
        )
    )

    leverage_threshold = (
        2.0 * parameter_count / n
    )

    df["leverage_threshold"] = leverage_threshold

    df["high_leverage"] = (
        df["leverage"] > leverage_threshold
    )
    residual_sse = (df["yll_residual"] ** 2).sum()
    residual_df = n - parameter_count

    if residual_df <= 0:
        raise ValueError(
            "Insufficient residual degrees of freedom."
        )

    residual_mse = residual_sse / residual_df
    residual_rmse = residual_mse ** 0.5

    df["studentized_residual"] = (
        df["yll_residual"]
        / (
            residual_rmse
            * (1.0 - df["leverage"]) ** 0.5
        )
    )

    df["candidate_interpretation"] = df.apply(
        lambda row: (
            "Lower burden than expected; high-leverage caution"
            if (
                row["yll_residual"] < 0
                and row["high_leverage"]
            )
            else (
                "Lower burden than expected"
                if row["yll_residual"] < 0
                else (
                    "Higher burden than expected; high-leverage caution"
                    if row["high_leverage"]
                    else "Higher burden than expected"
                )
            )
        ),
        axis=1,
    )

    df["model_slope"] = slope
    df["model_intercept"] = intercept

    df["robust_positive_deviance_candidate"] = (
        (df["yll_residual"] < 0)
        & (~df["high_leverage"])
    )

    df["strong_positive_deviance_candidate"] = (
        df["robust_positive_deviance_candidate"]
        & (df["studentized_residual"] <= -2.0)
    )

    if exclude_high_leverage:
        df = df[~df["high_leverage"]].copy()
    columns = [
        "fips",
        "ihme_location_name",
        "places_measure_id",
        "places_measurement_year",
        "places_age_adjusted_prevalence",
        "ihme_cause_id",
        "ihme_cause_name",
        "ihme_year",
        "ihme_yll_rate",
        "expected_ihme_yll_rate",
        "yll_residual",
        "standardized_residual",
        "studentized_residual",
        "leverage",
        "leverage_threshold",
        "high_leverage",
        "robust_positive_deviance_candidate",
        "strong_positive_deviance_candidate",
        "candidate_interpretation",
        "deviance_direction",
        "rucc_code",
        "rurality_group",
        "model_slope",
        "model_intercept",
    ]

    return (
        df[columns]
        .sort_values(
            "yll_residual",
            ascending=True,
        )
        .head(limit)
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_model_diagnostics(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    rurality_group: str | None = None,
) -> pd.DataFrame:
    """
    Return diagnostics for the simple linear relationship between
    CDC PLACES prevalence and IHME YLL rate.

    This is descriptive only and does not imply causation.
    """

    df = get_places_ihme_county_context(
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    df = df[
        df["places_age_adjusted_prevalence"].notna()
        & df["ihme_yll_rate"].notna()
    ].copy()

    def classify_rucc(code):
        if pd.isna(code):
            return None

        code = int(code)

        if 1 <= code <= 3:
            return "Metro"
        if code in (4, 6, 8):
            return "Nonmetro adjacent"
        if code in (5, 7, 9):
            return "Nonmetro not adjacent"

        return None

    df["rurality_group"] = df["rucc_code"].map(classify_rucc)

    if rurality_group is not None:
        allowed = {
            "Metro",
            "Nonmetro adjacent",
            "Nonmetro not adjacent",
        }

        if rurality_group not in allowed:
            raise ValueError(
                "rurality_group must be one of: "
                "Metro, Nonmetro adjacent, "
                "Nonmetro not adjacent."
            )

        df = df[df["rurality_group"] == rurality_group].copy()

    if len(df) < 2:
        raise ValueError(
            "At least two matched counties are required."
        )

    x = df["places_age_adjusted_prevalence"].astype(float)
    y = df["ihme_yll_rate"].astype(float)

    x_mean = x.mean()
    y_mean = y.mean()

    denominator = ((x - x_mean) ** 2).sum()

    if denominator == 0:
        raise ValueError(
            "PLACES prevalence has no variation."
        )

    slope = (
        ((x - x_mean) * (y - y_mean)).sum()
        / denominator
    )

    intercept = y_mean - slope * x_mean

    expected = intercept + slope * x
    residuals = y - expected

    sse = (residuals ** 2).sum()
    sst = ((y - y_mean) ** 2).sum()

    r_squared = (
        1.0 - (sse / sst)
        if sst != 0
        else float("nan")
    )

    rmse = (sse / len(df)) ** 0.5
    pearson_r = x.corr(y)

    result = pd.DataFrame(
        [
            {
                "places_measure_id": places_measure_id.upper(),
                "places_measurement_year": places_measurement_year,
                "ihme_cause_id": ihme_cause_id,
                "ihme_year": ihme_year,
                "rurality_group": rurality_group or "All matched counties",
                "counties": len(df),
                "pearson_r": pearson_r,
                "r_squared": r_squared,
                "rmse": rmse,
                "residual_mean": residuals.mean(),
                "residual_sd": residuals.std(ddof=1),
                "model_slope": slope,
                "model_intercept": intercept,
                "dataset": "CDC PLACES + IHME + USDA RUCC 2023",
            }
        ]
    )

    return result

@st.cache_data(show_spinner=False)
def get_places_ihme_race_disparity_context(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Convenience wrapper for Black-White IHME disparity context.
    """

    result = get_places_ihme_demographic_disparity_context(
        dimension="Race / ethnicity",
        group_a_id=4,
        group_b_id=5,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "black_yll_rate",
            "group_a_yll_lower": "black_yll_lower",
            "group_a_yll_upper": "black_yll_upper",
            "group_b_yll_rate": "white_yll_rate",
            "group_b_yll_lower": "white_yll_lower",
            "group_b_yll_upper": "white_yll_upper",
            "signed_yll_gap": "black_white_yll_gap",
            "yll_gap_magnitude": "black_white_yll_gap_magnitude",
            "relative_gap_percent": "black_white_relative_gap_percent",
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "Non-Latino, Black higher": "Black higher",
            "Non-Latino, White higher": "White higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "Non-Latino, Black clearly higher":
                "Black clearly higher",
            "Non-Latino, White clearly higher":
                "White clearly higher",
        }
    )

    return result

@st.cache_data(show_spinner=False)
def get_places_ihme_race_disparity_ranking(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    minimum_places_prevalence: float | None = None,
    require_nonoverlap: bool = False,
    limit: int = 25,
) -> pd.DataFrame:
    """
    Convenience wrapper for Black-White disparity ranking.
    """

    result = get_places_ihme_demographic_disparity_ranking(
        dimension="Race / ethnicity",
        group_a_id=4,
        group_b_id=5,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
        minimum_places_prevalence=minimum_places_prevalence,
        require_nonoverlap=require_nonoverlap,
        limit=limit,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "black_yll_rate",
            "group_a_yll_lower": "black_yll_lower",
            "group_a_yll_upper": "black_yll_upper",
            "group_b_yll_rate": "white_yll_rate",
            "group_b_yll_lower": "white_yll_lower",
            "group_b_yll_upper": "white_yll_upper",
            "signed_yll_gap": "black_white_yll_gap",
            "yll_gap_magnitude": "black_white_yll_gap_magnitude",
            "relative_gap_percent": "black_white_relative_gap_percent",
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "Non-Latino, Black higher": "Black higher",
            "Non-Latino, White higher": "White higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "Non-Latino, Black clearly higher":
                "Black clearly higher",
            "Non-Latino, White clearly higher":
                "White clearly higher",
        }
    )

    return result

@st.cache_data(show_spinner=False)
def get_places_ihme_sex_disparity_context(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Convenience wrapper for Male-Female IHME disparity context.
    """

    result = get_places_ihme_demographic_disparity_context(
        dimension="Sex",
        group_a_id=1,
        group_b_id=2,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    return result.rename(
        columns={
            "group_a_yll_rate": "male_yll_rate",
            "group_a_yll_lower": "male_yll_lower",
            "group_a_yll_upper": "male_yll_upper",
            "group_b_yll_rate": "female_yll_rate",
            "group_b_yll_lower": "female_yll_lower",
            "group_b_yll_upper": "female_yll_upper",
            "signed_yll_gap": "male_female_yll_gap",
            "yll_gap_magnitude": "male_female_yll_gap_magnitude",
            "relative_gap_percent": "male_female_relative_gap_percent",
        }
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_demographic_disparity_context(
    dimension: str,
    group_a_id: int,
    group_b_id: int,
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Combine canonical CDC PLACES county prevalence with the existing
    deterministic IHME demographic disparity ranking.

    The signed disparity is always:

        Group A YLL rate - Group B YLL rate

    PLACES is used as contextual county-level prevalence evidence.
    IHME provides the demographic YLL disparity.
    USDA RUCC provides rurality context.
    """

    places_measure_id = str(
        places_measure_id
    ).strip().upper()

    if not places_measure_id:
        raise ValueError(
            "places_measure_id must not be blank."
        )

    if dimension not in DISPARITY_DIMENSIONS:
        raise ValueError(
            f"Unsupported disparity dimension: {dimension}"
        )

    if int(group_a_id) == int(group_b_id):
        raise ValueError(
            "Group A and Group B must be different."
        )

    disparity = get_county_disparity_ranking(
        cause_id=ihme_cause_id,
        year=ihme_year,
        dimension=dimension,
        group_a_id=group_a_id,
        group_b_id=group_b_id,
    ).copy()

    from ai.evidence_integrity import require_values
    require_values(disparity, {"cause_id": ihme_cause_id, "year": ihme_year,
                               "group_a_id": group_a_id, "group_b_id": group_b_id})
    groups = get_disparity_groups(
        dimension
    ).copy()

    group_lookup = {
        int(row["group_id"]): row["group_name"]
        for _, row in groups.iterrows()
    }

    group_a_name = group_lookup.get(
        int(group_a_id)
    )

    group_b_name = group_lookup.get(
        int(group_b_id)
    )

    if group_a_name is None:
        raise ValueError(
            f"Unknown Group A id {group_a_id} "
            f"for dimension {dimension}."
        )

    if group_b_name is None:
        raise ValueError(
            f"Unknown Group B id {group_b_id} "
            f"for dimension {dimension}."
        )

    disparity = disparity.rename(
        columns={
            "location_name": "ihme_location_name",
            "cause_id": "ihme_cause_id", "year": "ihme_year",
            "group_a_value": "group_a_yll_rate",
            "group_a_lower": "group_a_yll_lower",
            "group_a_upper": "group_a_yll_upper",
            "group_b_value": "group_b_yll_rate",
            "group_b_lower": "group_b_yll_lower",
            "group_b_upper": "group_b_yll_upper",
            "absolute_gap": "signed_yll_gap",
            "absolute_gap_magnitude": (
                "yll_gap_magnitude"
            ),
            "relative_gap_percent": (
                "relative_gap_percent"
            ),
        }
    )

    places_sql = """
        SELECT
            e.geoid AS fips,
            e.geography_name AS places_location_name,
            e.measure_id AS places_measure_id,
            m.canonical_name AS places_measure_name,
            e.measurement_year AS places_measurement_year,
            e.age_adjusted_prevalence
                AS places_age_adjusted_prevalence,
            e.age_adjusted_ci_lower AS places_ci_lower,
            e.age_adjusted_ci_upper AS places_ci_upper
        FROM places.estimates AS e
        INNER JOIN places.measures AS m
            ON m.measure_id = e.measure_id
        WHERE e.geography_level = 'county'
          AND e.measure_id = ?
          AND e.measurement_year = ?
          AND e.carry_forward = FALSE
          AND e.age_adjusted_prevalence IS NOT NULL
    """

    places = run_query(
        places_sql,
        [
            places_measure_id,
            places_measurement_year,
        ],
    )

    require_values(places, {"places_measure_id": places_measure_id, "places_measurement_year": places_measurement_year})
    result = disparity.merge(
        places,
        on="fips",
        how="inner",
        validate="one_to_one",
    )

    rucc = run_query(
        """
        SELECT
            fips,
            rucc_code,
            metro_status,
            adjacency_status
        FROM geography.rucc_2023
        """,
        [],
    )

    result = result.merge(
        rucc,
        on="fips",
        how="left",
        validate="one_to_one",
    )

    result["disparity_direction"] = result[
        "signed_yll_gap"
    ].apply(
        lambda value: (
            f"{group_a_name} higher"
            if value > 0
            else (
                f"{group_b_name} higher"
                if value < 0
                else "Equal"
            )
        )
    )

    result["intervals_overlap"] = ~(
        (
            result["group_a_yll_lower"]
            > result["group_b_yll_upper"]
        )
        |
        (
            result["group_b_yll_lower"]
            > result["group_a_yll_upper"]
        )
    )

    result["clear_disparity_direction"] = result.apply(
        lambda row: (
            f"{group_a_name} clearly higher"
            if (
                row["group_a_yll_lower"]
                > row["group_b_yll_upper"]
            )
            else (
                f"{group_b_name} clearly higher"
                if (
                    row["group_b_yll_lower"]
                    > row["group_a_yll_upper"]
                )
                else "Intervals overlap"
            )
        ),
        axis=1,
    )

    result["ihme_dimension"] = dimension
    result["group_a"] = group_a_name
    result["group_b"] = group_b_name
    result["dataset"] = (
        "CDC PLACES + IHME + USDA RUCC 2023"
    )

    return (
        result.sort_values(
            [
                "signed_yll_gap",
                "fips",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_age_disparity_context(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
) -> pd.DataFrame:
    """
    Convenience wrapper for ages 60-64 versus ages 80-84
    IHME YLL disparity context.

    Signed disparity:
        Ages 60-64 YLL rate - Ages 80-84 YLL rate
    """

    result = get_places_ihme_demographic_disparity_context(
        dimension="Age group",
        group_a_id=17,
        group_b_id=30,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "age_60_64_yll_rate",
            "group_a_yll_lower": "age_60_64_yll_lower",
            "group_a_yll_upper": "age_60_64_yll_upper",
            "group_b_yll_rate": "age_80_84_yll_rate",
            "group_b_yll_lower": "age_80_84_yll_lower",
            "group_b_yll_upper": "age_80_84_yll_upper",
            "signed_yll_gap": "age_60_64_minus_80_84_yll_gap",
            "yll_gap_magnitude": (
                "age_60_64_minus_80_84_yll_gap_magnitude"
            ),
            "relative_gap_percent": (
                "age_60_64_minus_80_84_relative_gap_percent"
            ),
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "60 to 64 higher": "Ages 60-64 higher",
            "80 to 84 higher": "Ages 80-84 higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "60 to 64 clearly higher":
                "Ages 60-64 clearly higher",
            "80 to 84 clearly higher":
                "Ages 80-84 clearly higher",
        }
    )

    return result

@st.cache_data(show_spinner=False)
def get_places_ihme_demographic_disparity_ranking(
    dimension: str,
    group_a_id: int,
    group_b_id: int,
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    minimum_places_prevalence: float | None = None,
    require_nonoverlap: bool = False,
    limit: int = 25,
) -> pd.DataFrame:
    """
    Rank counties by signed IHME demographic YLL disparity while using
    CDC PLACES prevalence as contextual filtering evidence.

    Signed disparity:
        Group A YLL rate - Group B YLL rate

    PLACES prevalence remains a separate contextual measure.
    """

    if not isinstance(limit, int) or limit < 1:
        raise ValueError(
            "limit must be a positive integer."
        )

    if minimum_places_prevalence is not None:
        minimum_places_prevalence = float(
            minimum_places_prevalence
        )

        if minimum_places_prevalence < 0:
            raise ValueError(
                "minimum_places_prevalence must be non-negative."
            )

    df = get_places_ihme_demographic_disparity_context(
        dimension=dimension,
        group_a_id=group_a_id,
        group_b_id=group_b_id,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
    ).copy()

    if minimum_places_prevalence is not None:
        df = df[
            df["places_age_adjusted_prevalence"]
            >= minimum_places_prevalence
        ].copy()

    if require_nonoverlap:
        df = df[
            df["intervals_overlap"].eq(False)
        ].copy()

    return (
        df.sort_values(
            [
                "signed_yll_gap",
                "fips",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(limit)
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_sex_disparity_ranking(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    minimum_places_prevalence: float | None = None,
    require_nonoverlap: bool = False,
    limit: int = 25,
) -> pd.DataFrame:
    """
    Convenience wrapper for Male-Female disparity ranking.
    """

    result = get_places_ihme_demographic_disparity_ranking(
        dimension="Sex",
        group_a_id=1,
        group_b_id=2,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
        minimum_places_prevalence=minimum_places_prevalence,
        require_nonoverlap=require_nonoverlap,
        limit=limit,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "male_yll_rate",
            "group_a_yll_lower": "male_yll_lower",
            "group_a_yll_upper": "male_yll_upper",
            "group_b_yll_rate": "female_yll_rate",
            "group_b_yll_lower": "female_yll_lower",
            "group_b_yll_upper": "female_yll_upper",
            "signed_yll_gap": "male_female_yll_gap",
            "yll_gap_magnitude": "male_female_yll_gap_magnitude",
            "relative_gap_percent": "male_female_relative_gap_percent",
        }
    )

    return result


@st.cache_data(show_spinner=False)
def get_places_ihme_age_disparity_ranking(
    places_measure_id: str,
    places_measurement_year: int,
    ihme_cause_id: int,
    ihme_year: int,
    minimum_places_prevalence: float | None = None,
    require_nonoverlap: bool = False,
    limit: int = 25,
) -> pd.DataFrame:
    """
    Convenience wrapper for ages 60-64 versus ages 80-84 disparity ranking.
    """

    result = get_places_ihme_demographic_disparity_ranking(
        dimension="Age group",
        group_a_id=17,
        group_b_id=30,
        places_measure_id=places_measure_id,
        places_measurement_year=places_measurement_year,
        ihme_cause_id=ihme_cause_id,
        ihme_year=ihme_year,
        minimum_places_prevalence=minimum_places_prevalence,
        require_nonoverlap=require_nonoverlap,
        limit=limit,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "age_60_64_yll_rate",
            "group_a_yll_lower": "age_60_64_yll_lower",
            "group_a_yll_upper": "age_60_64_yll_upper",
            "group_b_yll_rate": "age_80_84_yll_rate",
            "group_b_yll_lower": "age_80_84_yll_lower",
            "group_b_yll_upper": "age_80_84_yll_upper",
            "signed_yll_gap": "age_60_64_minus_80_84_yll_gap",
            "yll_gap_magnitude": "age_60_64_minus_80_84_yll_gap_magnitude",
            "relative_gap_percent": "age_60_64_minus_80_84_relative_gap_percent",
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "60 to 64 higher": "Ages 60-64 higher",
            "80 to 84 higher": "Ages 80-84 higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "60 to 64 clearly higher": "Ages 60-64 clearly higher",
            "80 to 84 clearly higher": "Ages 80-84 clearly higher",
        }
    )

    return result

@st.cache_data(show_spinner=False)
def get_places_ihme_county_trend_context(
    fips: str,
    places_measure_id: str,
    ihme_cause_id: int,
) -> pd.DataFrame:
    """
    Return county-level CDC PLACES and IHME trends in one
    year-indexed context table.

    PLACES:
      - time axis = BRFSS measurement_year
      - canonical observations use carry_forward = FALSE
      - values are age-adjusted prevalence percentages

    IHME:
      - time axis = IHME year
      - values are YLL rates from the existing county trend API

    The two evidence systems remain analytically distinct.
    No composite measure is created.
    """

    normalized_fips = str(fips).strip().zfill(5)
    normalized_measure_id = str(
        places_measure_id
    ).strip().upper()

    if len(normalized_fips) != 5 or not normalized_fips.isdigit():
        raise ValueError(
            "fips must be a five-digit county FIPS code"
        )

    if not normalized_measure_id:
        raise ValueError(
            "places_measure_id must not be blank"
        )

    places = get_places_county_measure_trend(
        fips=normalized_fips,
        measure_id=normalized_measure_id,
    ).copy()

    from ai.evidence_integrity import require_values
    require_values(places, {"fips": normalized_fips, "measure_id": normalized_measure_id})
    places = places[
        places["carry_forward"].eq(False)
    ].copy()

    places = places.rename(
        columns={
            "measurement_year": "analysis_year",
            "geography_name": "places_location_name",
            "measure_id": "places_measure_id",
            "measure_name": "places_measure_name",
            "unit": "places_unit",
            "release_year": "places_release_year",
            "age_adjusted_prevalence": (
                "places_age_adjusted_prevalence"
            ),
            "age_adjusted_ci_lower": "places_ci_lower",
            "age_adjusted_ci_upper": "places_ci_upper",
        }
    )

    places = places[
        [
            "analysis_year",
            "fips",
            "places_location_name",
            "places_measure_id",
            "places_measure_name",
            "places_unit",
            "places_release_year",
            "places_age_adjusted_prevalence",
            "places_ci_lower",
            "places_ci_upper",
        ]
    ]

    ihme = get_cause_trend(
        fips=normalized_fips,
        cause_id=ihme_cause_id,
    ).copy()

    require_values(ihme, {"fips": normalized_fips, "cause_id": ihme_cause_id})
    ihme = ihme.rename(
        columns={
            "year": "analysis_year",
            "cause_id": "ihme_cause_id",
            "cause_name": "ihme_cause_name",
            "yll_rate": "ihme_yll_rate",
            "lower": "ihme_yll_lower",
            "upper": "ihme_yll_upper",
            "national_county_rank": "ihme_national_county_rank",
            "burden_percentile": "ihme_burden_percentile",
        }
    )

    ihme = ihme[
        [
            "analysis_year", "fips",
            "ihme_cause_id",
            "ihme_cause_name",
            "ihme_yll_rate",
            "ihme_yll_lower",
            "ihme_yll_upper",
            "ihme_national_county_rank",
            "ihme_burden_percentile",
        ]
    ]

    result = places.merge(
        ihme,
        on=["analysis_year", "fips"],
        how="outer",
        validate="one_to_one",
    )


    result["places_available"] = result[
        "places_age_adjusted_prevalence"
    ].notna()

    result["ihme_available"] = result[
        "ihme_yll_rate"
    ].notna()

    result["same_year_overlap"] = (
        result["places_available"]
        & result["ihme_available"]
    )

    result["places_dataset"] = "CDC PLACES"
    result["ihme_dataset"] = "IHME"

    return (
        result.sort_values(
            "analysis_year"
        )
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_demographic_disparity_trend_context(
    fips: str,
    dimension: str,
    group_a_id: int,
    group_b_id: int,
    places_measure_id: str,
    ihme_cause_id: int,
) -> pd.DataFrame:
    """
    Combine canonical CDC PLACES county prevalence history with an
    IHME demographic disparity trend.

    PLACES:
      - time axis = BRFSS measurement year
      - canonical observations exclude carry-forward rows
      - values remain age-adjusted prevalence percentages

    IHME:
      - time axis = IHME year
      - disparity = Group A YLL rate - Group B YLL rate

    No composite measure is created.
    """

    normalized_fips = str(fips).strip().zfill(5)
    normalized_measure_id = str(
        places_measure_id
    ).strip().upper()

    if len(normalized_fips) != 5 or not normalized_fips.isdigit():
        raise ValueError(
            "fips must be a five-digit county FIPS code"
        )

    if not normalized_measure_id:
        raise ValueError(
            "places_measure_id must not be blank"
        )

    if dimension not in DISPARITY_DIMENSIONS:
        raise ValueError(
            f"Unsupported disparity dimension: {dimension}"
        )

    if int(group_a_id) == int(group_b_id):
        raise ValueError(
            "Group A and Group B must be different."
        )

    groups = get_disparity_groups(
        dimension
    ).copy()

    group_lookup = {
        int(row["group_id"]): row["group_name"]
        for _, row in groups.iterrows()
    }

    group_a_name = group_lookup.get(
        int(group_a_id)
    )

    group_b_name = group_lookup.get(
        int(group_b_id)
    )

    if group_a_name is None:
        raise ValueError(
            f"Unknown Group A id {group_a_id} "
            f"for dimension {dimension}."
        )

    if group_b_name is None:
        raise ValueError(
            f"Unknown Group B id {group_b_id} "
            f"for dimension {dimension}."
        )

    places = get_places_county_measure_trend(
        fips=normalized_fips,
        measure_id=normalized_measure_id,
    ).copy()

    places = places[
        places["carry_forward"].eq(False)
    ].copy()

    places = places.rename(
        columns={
            "measurement_year": "analysis_year",
            "geography_name": "places_location_name",
            "measure_id": "places_measure_id",
            "measure_name": "places_measure_name",
            "unit": "places_unit",
            "release_year": "places_release_year",
            "age_adjusted_prevalence":
                "places_age_adjusted_prevalence",
            "age_adjusted_ci_lower":
                "places_ci_lower",
            "age_adjusted_ci_upper":
                "places_ci_upper",
        }
    )

    places = places[
        [
            "analysis_year",
            "fips",
            "places_location_name",
            "places_measure_id",
            "places_measure_name",
            "places_unit",
            "places_release_year",
            "places_age_adjusted_prevalence",
            "places_ci_lower",
            "places_ci_upper",
        ]
    ]

    disparity = get_county_disparity_trend(
        fips=normalized_fips,
        cause_id=ihme_cause_id,
        dimension=dimension,
        group_a_id=group_a_id,
        group_b_id=group_b_id,
    ).copy()

    disparity = disparity.rename(
        columns={
            "year": "analysis_year",
            "group_a_value": "group_a_yll_rate",
            "group_a_lower": "group_a_yll_lower",
            "group_a_upper": "group_a_yll_upper",
            "group_b_value": "group_b_yll_rate",
            "group_b_lower": "group_b_yll_lower",
            "group_b_upper": "group_b_yll_upper",
            "absolute_gap": "signed_yll_gap",
            "absolute_gap_magnitude":
                "yll_gap_magnitude",
        }
    )

    disparity["intervals_overlap"] = ~(
        (
            disparity["group_a_yll_lower"]
            > disparity["group_b_yll_upper"]
        )
        |
        (
            disparity["group_b_yll_lower"]
            > disparity["group_a_yll_upper"]
        )
    )

    disparity["disparity_direction"] = disparity[
        "signed_yll_gap"
    ].apply(
        lambda value: (
            f"{group_a_name} higher"
            if value > 0
            else (
                f"{group_b_name} higher"
                if value < 0
                else "Equal"
            )
        )
    )

    disparity["clear_disparity_direction"] = disparity.apply(
        lambda row: (
            f"{group_a_name} clearly higher"
            if (
                row["group_a_yll_lower"]
                > row["group_b_yll_upper"]
            )
            else (
                f"{group_b_name} clearly higher"
                if (
                    row["group_b_yll_lower"]
                    > row["group_a_yll_upper"]
                )
                else "Intervals overlap"
            )
        ),
        axis=1,
    )

    disparity["ihme_cause_id"] = int(
        ihme_cause_id
    )

    disparity["ihme_dimension"] = dimension
    disparity["group_a_id"] = int(group_a_id)
    disparity["group_b_id"] = int(group_b_id)
    disparity["group_a"] = group_a_name
    disparity["group_b"] = group_b_name

    result = places.merge(
        disparity,
        on="analysis_year",
        how="outer",
        validate="one_to_one",
    )

    result["fips"] = result["fips"].fillna(
        normalized_fips
    )

    result["places_available"] = result[
        "places_age_adjusted_prevalence"
    ].notna()

    result["ihme_available"] = result[
        "signed_yll_gap"
    ].notna()

    result["same_year_overlap"] = (
        result["places_available"]
        & result["ihme_available"]
    )

    result["places_dataset"] = "CDC PLACES"
    result["ihme_dataset"] = "IHME"

    return (
        result.sort_values(
            "analysis_year"
        )
        .reset_index(drop=True)
    )

@st.cache_data(show_spinner=False)
def get_places_ihme_race_disparity_trend_context(
    fips: str,
    places_measure_id: str,
    ihme_cause_id: int,
) -> pd.DataFrame:
    result = get_places_ihme_demographic_disparity_trend_context(
        fips=fips,
        dimension="Race / ethnicity",
        group_a_id=4,
        group_b_id=5,
        places_measure_id=places_measure_id,
        ihme_cause_id=ihme_cause_id,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "black_yll_rate",
            "group_a_yll_lower": "black_yll_lower",
            "group_a_yll_upper": "black_yll_upper",
            "group_b_yll_rate": "white_yll_rate",
            "group_b_yll_lower": "white_yll_lower",
            "group_b_yll_upper": "white_yll_upper",
            "signed_yll_gap": "black_white_yll_gap",
            "yll_gap_magnitude": "black_white_yll_gap_magnitude",
            "relative_gap_percent": "black_white_relative_gap_percent",
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "Non-Latino, Black higher": "Black higher",
            "Non-Latino, White higher": "White higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "Non-Latino, Black clearly higher":
                "Black clearly higher",
            "Non-Latino, White clearly higher":
                "White clearly higher",
        }
    )

    return result


@st.cache_data(show_spinner=False)
def get_places_ihme_sex_disparity_trend_context(
    fips: str,
    places_measure_id: str,
    ihme_cause_id: int,
) -> pd.DataFrame:
    result = get_places_ihme_demographic_disparity_trend_context(
        fips=fips,
        dimension="Sex",
        group_a_id=1,
        group_b_id=2,
        places_measure_id=places_measure_id,
        ihme_cause_id=ihme_cause_id,
    ).copy()

    return result.rename(
        columns={
            "group_a_yll_rate": "male_yll_rate",
            "group_a_yll_lower": "male_yll_lower",
            "group_a_yll_upper": "male_yll_upper",
            "group_b_yll_rate": "female_yll_rate",
            "group_b_yll_lower": "female_yll_lower",
            "group_b_yll_upper": "female_yll_upper",
            "signed_yll_gap": "male_female_yll_gap",
            "yll_gap_magnitude": "male_female_yll_gap_magnitude",
            "relative_gap_percent": "male_female_relative_gap_percent",
        }
    )


@st.cache_data(show_spinner=False)
def get_places_ihme_age_disparity_trend_context(
    fips: str,
    places_measure_id: str,
    ihme_cause_id: int,
) -> pd.DataFrame:
    result = get_places_ihme_demographic_disparity_trend_context(
        fips=fips,
        dimension="Age group",
        group_a_id=17,
        group_b_id=30,
        places_measure_id=places_measure_id,
        ihme_cause_id=ihme_cause_id,
    ).copy()

    result = result.rename(
        columns={
            "group_a_yll_rate": "age_60_64_yll_rate",
            "group_a_yll_lower": "age_60_64_yll_lower",
            "group_a_yll_upper": "age_60_64_yll_upper",
            "group_b_yll_rate": "age_80_84_yll_rate",
            "group_b_yll_lower": "age_80_84_yll_lower",
            "group_b_yll_upper": "age_80_84_yll_upper",
            "signed_yll_gap": "age_60_64_minus_80_84_yll_gap",
            "yll_gap_magnitude":
                "age_60_64_minus_80_84_yll_gap_magnitude",
            "relative_gap_percent":
                "age_60_64_minus_80_84_relative_gap_percent",
        }
    )

    result["disparity_direction"] = result[
        "disparity_direction"
    ].replace(
        {
            "60 to 64 higher": "Ages 60-64 higher",
            "80 to 84 higher": "Ages 80-84 higher",
        }
    )

    result["clear_disparity_direction"] = result[
        "clear_disparity_direction"
    ].replace(
        {
            "60 to 64 clearly higher":
                "Ages 60-64 clearly higher",
            "80 to 84 clearly higher":
                "Ages 80-84 clearly higher",
        }
    )

    return result