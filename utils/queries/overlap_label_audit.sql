/* Generates tables/threew_temporal_analysis/overlap_label_audit.csv */

WITH overlap_pairs AS (
    SELECT
        well,
        file_a,
        file_b,
        first_common_timestamp,
        last_common_timestamp,
        n_common_timestamps
    FROM read_csv_auto(
        '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/tables/threew_temporal_analysis/overlaps.csv'
    )
),

parquet_rows AS (
    SELECT *
    FROM read_parquet(
        '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/3W/**/*.parquet',
        filename = true
    )
),

overlap_data AS (
    SELECT
        p.well,
        p.file_a,
        p.file_b,
        p.n_common_timestamps AS expected_timestamps,

        a.timestamp,

        a.class AS class_a,
        b.class AS class_b,

        a.state AS state_a,
        b.state AS state_b

    FROM overlap_pairs p

    INNER JOIN parquet_rows a
        ON ends_with(a.filename, p.file_a)
        AND a.timestamp BETWEEN
            p.first_common_timestamp AND p.last_common_timestamp

    INNER JOIN parquet_rows b
        ON ends_with(b.filename, p.file_b)
        AND b.timestamp = a.timestamp
),

overlap_stats AS (
    SELECT
        well,
        file_a,
        file_b,
        expected_timestamps,

        COUNT(*) AS observed_timestamps,

        COUNT(class_a) AS class_a_filled,
        COUNT(class_b) AS class_b_filled,

        COUNT(state_a) AS state_a_filled,
        COUNT(state_b) AS state_b_filled

    FROM overlap_data
    GROUP BY
        well,
        file_a,
        file_b,
        expected_timestamps
)

SELECT
    well,
    file_a,
    file_b,

    expected_timestamps,
    observed_timestamps,

    class_a_filled,
    observed_timestamps - class_a_filled AS class_a_null,

    class_b_filled,
    observed_timestamps - class_b_filled AS class_b_null,

    CASE
        WHEN class_a_filled = observed_timestamps
         AND class_b_filled = 0
            THEN 'A_FILLED_B_NULL'

        WHEN class_a_filled = 0
         AND class_b_filled = observed_timestamps
            THEN 'A_NULL_B_FILLED'

        WHEN class_a_filled = observed_timestamps
         AND class_b_filled = observed_timestamps
            THEN 'BOTH_FILLED'

        WHEN class_a_filled = 0
         AND class_b_filled = 0
            THEN 'BOTH_NULL'

        ELSE 'MIXED'
    END AS class_status,

    state_a_filled,
    observed_timestamps - state_a_filled AS state_a_null,

    state_b_filled,
    observed_timestamps - state_b_filled AS state_b_null,

    CASE
        WHEN state_a_filled = observed_timestamps
         AND state_b_filled = 0
            THEN 'A_FILLED_B_NULL'

        WHEN state_a_filled = 0
         AND state_b_filled = observed_timestamps
            THEN 'A_NULL_B_FILLED'

        WHEN state_a_filled = observed_timestamps
         AND state_b_filled = observed_timestamps
            THEN 'BOTH_FILLED'

        WHEN state_a_filled = 0
         AND state_b_filled = 0
            THEN 'BOTH_NULL'

        ELSE 'MIXED'
    END AS state_status,

    CASE
        WHEN observed_timestamps = expected_timestamps
            THEN 'OK'
        ELSE 'TIMESTAMP_COUNT_MISMATCH'
    END AS timestamp_status

FROM overlap_stats

ORDER BY well, file_a, file_b;