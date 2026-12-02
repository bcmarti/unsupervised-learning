SELECT
    status,
    COUNT(*) AS total
FROM read_csv('tables/threew_temporal_analysis/adjacent_file_continuity.csv')
GROUP BY status
ORDER BY total DESC;

/*
status	total
overlap	911
gap	168
*/