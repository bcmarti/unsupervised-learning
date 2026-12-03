# 3W Temporal Analysis

This directory contains temporal analyses of the Petrobras 3W dataset, focusing on the continuity of observations within individual files and across different files belonging to the same well.

The main objectives are to identify temporal gaps and overlaps, investigate the consistency of overlapping observations, and assess the feasibility of stitching files together to reconstruct longer continuous time series.

## Data Generation

The tables in this directory are generated through two complementary approaches:

- **`check_3w_overlap.py`:** Generates the primary temporal continuity and overlap analyses, including file-level continuity, adjacent file comparisons, and temporal relationships between file pairs.
- **Auxiliary SQL queries:** Used for additional investigations, including signal and label comparisons across overlapping periods, label completeness audits, and detailed examination of specific overlap cases.

The SQL queries were developed to operate directly on the original Parquet files and the intermediate CSV tables.

## Files and Column Descriptions

### 1. `file_continuity.csv`

Provides a file-level temporal continuity analysis, evaluating the timestamps within each individual Parquet file.

| Column | Description |
|---|---|
| `event_idx` | Index identifying the event in the dataset. |
| `well` | Identifier of the well associated with the event. |
| `file_name` | Name or relative path of the Parquet file. |
| `event_class` | Event class associated with the file. |
| `start` | Timestamp of the first observation. |
| `end` | Timestamp of the last observation. |
| `n_samples` | Total number of samples in the file. |
| `n_gaps` | Number of temporal gaps identified within the file. |
| `n_irregular_intervals` | Number of intervals that do not follow the expected sampling frequency. |
| `internal_continuity_complete` | Indicates whether the file has complete internal temporal continuity. |
| `gap_intervals` | Details of the temporal gaps identified within the file. |

### 2. `adjacent_file_continuity.csv`

Analyzes the temporal relationship between consecutive files from the same well, identifying whether there is a gap or overlap between their observation periods.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the adjacent pair. |
| `file_b` | Second file in the adjacent pair. |
| `end_a` | Timestamp of the last observation in the first file. |
| `start_b` | Timestamp of the first observation in the second file. |
| `delta` | Time difference between the end of file A and the start of file B. |
| `status` | Temporal relationship between the files, indicating a gap or overlap. |

### 3. `all_file_pairs.csv`

Contains temporal comparisons between all possible file pairs belonging to the same well, rather than considering only consecutive files.

This analysis helps identify overlaps that may not be detected by examining adjacent files alone.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the pair. |
| `file_b` | Second file in the pair. |
| `start_a` | First observation timestamp in file A. |
| `end_a` | Last observation timestamp in file A. |
| `start_b` | First observation timestamp in file B. |
| `end_b` | Last observation timestamp in file B. |
| `interval_overlap` | Indicates whether the observation intervals overlap. |
| `overlap_start` | Beginning of the overlapping interval, when applicable. |
| `overlap_end` | End of the overlapping interval, when applicable. |
| `n_common_timestamps` | Number of timestamps shared by both files. |

### 4. `overlaps.csv`

Contains the identified overlapping file pairs and their exact shared observation intervals.

Unlike `all_file_pairs.csv`, this table focuses exclusively on pairs with common timestamps.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the overlapping pair. |
| `file_b` | Second file in the overlapping pair. |
| `interval_start` | Beginning of the overlapping interval. |
| `interval_end` | End of the overlapping interval. |
| `first_common_timestamp` | First timestamp actually shared by both files. |
| `last_common_timestamp` | Last timestamp actually shared by both files. |
| `n_common_timestamps` | Total number of shared timestamps. |

### 5. `overlap_comparisons.csv`

Contains comparisons of signal and label values across overlapping file pairs.

The purpose is to determine whether the same timestamps contain identical observations or whether discrepancies exist between the files.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the pair. |
| `file_b` | Second file in the pair. |
| `n_common_timestamps` | Number of timestamps compared. |
| `signals_equal` | Indicates whether all compared signal columns are identical across the shared timestamps. |
| `signal_columns_compared` | Number of signal columns included in the comparison. |
| `signal_different_columns` | Signal columns containing differences between the files. |
| `signal_columns_only_a` | Signal columns available only in file A. |
| `signal_columns_only_b` | Signal columns available only in file B. |
| `labels_equal` | Indicates whether the label columns are identical across the shared timestamps. |
| `labels_different_columns` | Label columns containing differences between the files. |

### 6. `well_temporal_summary.csv`

Provides an aggregated temporal summary for each well.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `gap` | Number of temporal gaps identified for the well. |
| `overlap` | Number of temporal overlaps identified for the well. |

### 7. `overlap_label_audit.csv`

Contains a detailed audit of `class` and `state` completeness across all overlapping file pairs.

For each pair, it counts the number of non-null and null values in both files, allowing the identification of complementary labels and partially annotated overlaps.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the overlapping pair. |
| `file_b` | Second file in the overlapping pair. |
| `expected_timestamps` | Expected number of shared timestamps, obtained from the overlap analysis. |
| `observed_timestamps` | Number of timestamps actually compared during the audit. |
| `class_a_filled` | Number of non-null `class` values in file A. |
| `class_a_null` | Number of null `class` values in file A. |
| `class_b_filled` | Number of non-null `class` values in file B. |
| `class_b_null` | Number of null `class` values in file B. |
| `class_status` | Classification of the `class` completeness pattern across the two files. |
| `state_a_filled` | Number of non-null `state` values in file A. |
| `state_a_null` | Number of null `state` values in file A. |
| `state_b_filled` | Number of non-null `state` values in file B. |
| `state_b_null` | Number of null `state` values in file B. |
| `state_status` | Classification of the `state` completeness pattern across the two files. |
| `timestamp_status` | Indicates whether the observed timestamp count matches the expected count. |

The status columns distinguish between fully complementary annotations, and cases where both files have overlapping annotations (`MIXED`).

### 8. `mixed_class_overlaps.csv`

Contains only the overlapping file pairs classified as `MIXED` in the label completeness audit.

This table isolates exceptional cases in which the annotation completeness pattern does not follow the usual fully populated versus fully null behavior.

It retains the same columns as `overlap_label_audit.csv`, allowing these cases to be investigated individually without filtering the complete audit table.

### 9. `one_event_overlap_analysis.csv`

Contains timestamp-level comparisons for specific overlapping cases in which one of the files have at least one populated annotation (check `mixed_class_overlaps.csv`).

It is used to investigate whether the overlapping annotations agree when both files contain non-null values at the same timestamp.

| Column | Description |
|---|---|
| `well` | Identifier of the well. |
| `file_a` | First file in the overlapping pair. |
| `file_b` | Second file in the overlapping pair. |
| `timestamp` | Shared timestamp being investigated. |
| `class_a` | `class` value in file A. |
| `class_b` | `class` value in file B. |
| `class_different` | Indicates whether the two `class` values differ. |
| `state_a` | `state` value in file A. |
| `state_b` | `state` value in file B. |
| `state_different` | Indicates whether the two `state` values differ. |

## Main Findings and Stitching Feasibility

The overlap analyses indicate a consistent pattern across the investigated files.

### Signal consistency

The comparisons show that the differences between overlapping observations are restricted to the `class` and `state` columns. The other signal columns have identical values across the shared timestamps in the analyzed overlaps.

This suggests that overlapping files generally contain duplicate measurements of the same underlying observations, rather than independent or conflicting signal measurements.

### Label complementarity

In most overlapping cases, one file contains fully populated `class` and `state` columns, while the corresponding columns in the other file are entirely null.

A small number of cases exhibit partial annotation patterns. In particular, some overlapping pairs contain a single populated annotation in the second file. Timestamp-level comparisons of these cases showed that the populated `class` and `state` values were identical to those in the first file.

These findings suggest that the differences between overlapping files are primarily related to annotation availability rather than disagreements in the underlying measurements or labels.

### Implications for data stitching

The observed consistency supports the feasibility of stitching overlapping files together to reconstruct longer time series for each well.

A potential stitching strategy would involve:

1. Combining observations chronologically for each well.
2. Identifying and removing duplicate timestamps.
3. Retaining identical signal values from one of the overlapping files.
4. Resolving `class` and `state` by preserving the non-null annotation whenever only one file contains a value.
5. Checking for conflicting non-null annotations before consolidating shared timestamps.
6. Preserving timestamps without annotations as null rather than assigning artificial labels.

The resulting consolidated time series could help recover longer continuous observation periods and potentially reveal additional instances of the progression from normal behavior to transient states and, eventually, anomalies:

**Normal → Transient → Anomaly**

This is particularly relevant for investigating additional anomaly occurrences and expanding the available temporal data for subsequent experiments, including unsupervised time-series learning with MOMENT.

---

## Summary

The analyses in this directory characterize the temporal organization of the 3W dataset at both file and well levels.

They establish that:

- Different files belonging to the same well may have overlapping observation periods.
- Signal measurements are consistent across the investigated overlaps.
- Differences in overlapping observations are restricted to `class` and `state`.
- Most overlaps exhibit complementary annotation availability.
- The observed partially annotated cases also show agreement in the timestamps where both files contain labels.

Together, these findings provide a basis for developing a stitching pipeline to reconstruct longer time series and investigate additional normal-to-anomaly transitions in the 3W dataset.