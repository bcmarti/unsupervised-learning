/* Generates tables/threew_temporal_analysis/one_event_overlap_analysis.csv */

WITH candidate_pairs AS (
    SELECT
        well,
        file_a,
        file_b
    FROM read_csv_auto(
        '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/tables/threew_temporal_analysis/overlap_label_audit.csv'
    )
    WHERE class_a_filled = observed_timestamps
      AND class_b_filled = 1
),

parquet_rows AS (
    SELECT *
    FROM read_parquet(
        '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/3W/**/*.parquet',
        filename = true
    )
)

SELECT
    p.well,
    p.file_a,
    p.file_b,

    a.timestamp,

    a.class AS class_a,
    b.class AS class_b,
    a.class IS DISTINCT FROM b.class AS class_different,

    a.state AS state_a,
    b.state AS state_b,
    a.state IS DISTINCT FROM b.state AS state_different

FROM candidate_pairs p

INNER JOIN parquet_rows a
    ON ends_with(a.filename, p.file_a)

INNER JOIN parquet_rows b
    ON ends_with(b.filename, p.file_b)
    AND b.timestamp = a.timestamp

WHERE b.class IS NOT NULL

ORDER BY
    p.well,
    p.file_a,
    a.timestamp;