/* Generates tables/threew_temporal_analysis/mixed_class_overlaps.csv */

SELECT
    well,
    file_a,
    file_b,
    expected_timestamps,
    observed_timestamps,
    class_a_filled,
    class_a_null,
    class_b_filled,
    class_b_null,
    class_status,
    state_a_filled,
    state_a_null,
    state_b_filled,
    state_b_null,
    state_status
FROM read_csv_auto(
    '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/tables/threew_temporal_analysis/overlap_label_audit.csv'
)
WHERE class_status = 'MIXED'
   OR state_status = 'MIXED'
ORDER BY well, file_a, file_b;