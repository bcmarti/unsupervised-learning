# Tables

This directory contains tables and intermediate datasets generated during the analysis of the Petrobras 3W dataset. These tables support the investigation of well observation periods, event transition durations, and the temporal structure of the dataset.

## Directory Structure

### `well_date_ranges`

Contains the analysis of the initial and final observation timestamps for each well in the 3W dataset.

The purpose of this analysis is to identify the temporal boundaries of the available observations for each well, supporting the extraction of additional unlabeled data.

By identifying these boundaries, we can investigate time periods outside the currently available labeled observations. Since observations are known to exist within the identified initial and final dates, these ranges provide a reference for locating additional data that may be useful for unsupervised learning experiments.

### `threew_transition_duration`

Contains the analysis of event durations and the temporal progression from normal operation through transient states to anomalous conditions in the 3W dataset.

The table describes the different stages of an event and helps characterize how long transitions take before an anomaly is reached, as well as cases where the observation ends before an anomaly occurs.

**Column descriptions:**

| Column | Description |
|---|---|
| `event_idx` | Unique index identifying the event in the dataset. |
| `event_class` | Class associated with the event. |
| `error_class` | Anomaly or error class associated with the event. |
| `normal_start` | Timestamp marking the beginning of the normal operating period. |
| `normal_end` | Timestamp marking the end of the normal operating period. |
| `normal_duration` | Duration of the normal operating period. |
| `transition_time` | Timestamp marking the beginning of the transition from normal operation. |
| `transient_class` | Class identifying the transient state associated with the transition. |
| `transient_duration` | Duration of the transient period. |
| `anomaly_start` | Timestamp marking the beginning of the anomalous period, when reached. |
| `anomaly_duration` | Duration of the observed anomalous period. |
| `reached_anomaly` | Indicates whether the event progressed to an anomalous state during the observation period. |
| `last_observed_time` | Timestamp of the last available observation for the event. |
| `observation_end` | Timestamp marking the end of the observation period considered in the analysis. |

### `test_transition_durations`

Contains a complementary analysis of transition durations, intended for testing and further investigation of event temporal characteristics.

It includes the normal, transient, and anomalous stages, along with additional information to identify unexpected class transitions and events that did not reach an anomaly.

**Column descriptions:**

| Column | Description |
|---|---|
| `event_idx` | Unique index identifying the event in the dataset. |
| `event_class` | Class associated with the event. |
| `error_class` | Anomaly or error class associated with the event. |
| `transient_class` | Class identifying the transient state associated with the transition. |
| `normal_start` | Timestamp marking the beginning of the normal operating period. |
| `transition_time` | Timestamp marking the beginning of the transition from normal operation. |
| `normal_duration` | Duration of the normal operating period. |
| `transient_duration` | Duration of the transient period. |
| `anomaly_duration` | Duration of the observed anomalous period. |
| `anomaly_start` | Timestamp marking the beginning of the anomalous period, when reached. |
| `anomaly_end` | Timestamp marking the end of the anomalous period, when available. |
| `reached_anomaly` | Indicates whether the event progressed to an anomalous state during the observation period. |
| `unexpected_class` | Identifies the occurrence of an unexpected class during the analyzed event. |
| `observation_end` | Timestamp marking the end of the observation period considered in the analysis. |

### `threew_transition_summary.csv`

Contains an aggregated summary of the transition analysis, providing an overview of the temporal progression from normal operating conditions through transient behavior to the onset of failure in the 3W dataset.

Under the current organization of the dataset, the analysis identifies **107 continuous transition periods** from normal behavior to the onset of failure. The table summarizes the number of transitions and their average durations, grouped by anomaly class.

**Column descriptions:**

| Column | Description |
|---|---|
| `error_class` | Anomaly or error class associated with the transitions. |
| `total_transitions` | Total number of continuous transition periods identified for the corresponding error class. |
| `reached_anomaly` | Number of transitions that reached the anomalous state. |
| `mean_normal_duration` | Average duration of the normal operating period before the transition. |
| `mean_transient_duration` | Average duration of the transient period preceding the anomaly. |
| `mean_anomaly_duration` | Average duration of the observed anomalous period. |
| `did_not_reach_anomaly` | Number of transitions that did not reach the anomalous state within the available observation period. |

This summary provides a high-level characterization of transition behavior and helps assess the availability and duration of normal, transient, and anomalous periods for subsequent time-series experiments.

### `threew_temporal_analysis/`

Contains temporal analyses of the 3W dataset, focusing on the continuity of observations across files.

The analyses investigate:

- **Temporal gaps:** periods between consecutive files in which no observations are available.
- **Temporal overlaps:** periods in which multiple files contain observations for the same timestamps.
- **Signal consistency:** comparisons of signal values across overlapping files.
- **Label consistency:** comparisons of `class` and `state` values across overlapping periods.
- **Stitching feasibility:** investigation of whether overlapping files can be consolidated into continuous time series without losing information or introducing inconsistencies.

This directory contains its own `README.md`, providing detailed documentation of the generated tables, their columns, and the methodology used in the temporal analyses.

---

## Notes

These tables are intermediate analysis artifacts intended to support dataset characterization, data exploration, and the development of preprocessing strategies for subsequent experiments.

They should not be interpreted as the final processed dataset.