SELECT
    class_status,
    state_status,
    timestamp_status,
    COUNT(*) AS total_overlaps
FROM read_csv_auto(
    '/nfs/home/bruno.martins/projeto_mestrado/unsupervised_learning/tables/threew_temporal_analysis/overlap_label_audit.csv'
)
GROUP BY
    class_status,
    state_status,
    timestamp_status
ORDER BY total_overlaps DESC;

/*
| class_status    | state_status    | timestamp_status | total_overlaps |
| --------------- | --------------- | ---------------- | -------------- |
| A_FILLED_B_NULL | A_FILLED_B_NULL | OK               | 896            |
| MIXED           | MIXED           | OK               | 16             |
*/