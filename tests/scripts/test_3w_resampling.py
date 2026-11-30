import inspect
import time
from statistics import median

import numpy as np
import pandas as pd

from ThreeWToolkit.dataset import ParquetDatasetConfig
from ThreeWToolkit.core.dataset_outputs import DatasetOutputs
from ThreeWToolkit.core.base_clustering import ResamplingConfig
from ThreeWToolkit.clustering import TimeSeriesResampler

from resampler import ResampledParquetDataset


# ============================================================
# CONFIGURATION
# ============================================================

THREEW_PATH = "3W"

EVENT_INDEX = 0

STEP_SIZE = 60
STEP_METHOD = "slice"

BENCHMARK_REPEATS = 5

SIGNAL_COLUMNS = [
    'ABER-CKGL', 'ABER-CKP', 'ESTADO-DHSV', 'ESTADO-M1',
    'ESTADO-M2', 'ESTADO-PXO', 'ESTADO-SDV-GL', 'ESTADO-SDV-P',
    'ESTADO-W1', 'ESTADO-W2', 'ESTADO-XO', 'P-ANULAR',
    'P-JUS-BS', 'P-JUS-CKGL', 'P-JUS-CKP', 'P-MON-CKGL',
    'P-MON-CKP', 'P-MON-SDV-P', 'P-PDG', 'PT-P',
    'P-TPT', 'QBS', 'QGL', 'T-JUS-CKP',
    'T-MON-CKP', 'T-PDG', 'T-TPT',
]


# ============================================================
# HELPERS
# ============================================================

def section(title):
    print(f"\n{'=' * 70}")
    print(title)
    print('=' * 70, flush=True)


def describe_object(name, obj):
    print(f"\n{name}")
    print(f"  Type: {type(obj)}")
    print(f"  MRO: {type(obj).__mro__}")
    print(f"  Attributes: {list(vars(obj).keys()) if hasattr(obj, '__dict__') else 'N/A'}")

    if hasattr(obj, "__dict__"):
        for key, value in vars(obj).items():
            if key == "files_events":
                print(f"  {key}: {len(value)} files")
                print(f"    First files: {value[:3]}")
            elif key == "_source_dataset":
                print(f"  {key}: {type(value)}")
            elif key == "resampler":
                print(f"  {key}: {type(value)}")
            else:
                print(f"  {key}: {value}")


def describe_event(name, event):
    print(f"\n{name}")
    print(f"  Type: {type(event)}")
    print(f"  Attributes: {list(vars(event).keys())}")

    for key, value in vars(event).items():
        if isinstance(value, pd.DataFrame):
            print(f"  {key}: DataFrame {value.shape}")
        elif isinstance(value, pd.Series):
            print(f"  {key}: Series {value.shape}")
        else:
            print(f"  {key}: {value}")


def describe_signal(name, signal):
    print(f"\n{name}")
    print(f"  Shape: {signal.shape}")
    print(f"  Index type: {type(signal.index)}")
    print(f"  Index name: {signal.index.name}")
    print(f"  Index range: {signal.index.min()} -> {signal.index.max()}")
    print(f"  Columns ({len(signal.columns)}): {signal.columns.tolist()}")
    print(f"  Dtypes:\n{signal.dtypes}")

    if isinstance(signal.index, pd.DatetimeIndex):
        deltas = signal.index.to_series().diff().dropna()

        if not deltas.empty:
            print(f"  Median interval: {deltas.median()}")
            print(f"  Min interval: {deltas.min()}")
            print(f"  Max interval: {deltas.max()}")


def measure_execution(function, repeats=BENCHMARK_REPEATS):
    times = []

    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)

    return times


# ============================================================
# 1. LOAD ORIGINAL DATASET
# ============================================================

section("[1/7] Loading original ParquetDataset")

threew = ParquetDatasetConfig(
    path=THREEW_PATH,
    event_type=["real"],
    target_class=[0],
    columns=SIGNAL_COLUMNS,
).build()

print(f"Events: {len(threew)}")

describe_object("Original dataset", threew)

print("\nParquetDataset inheritance:")
print(f"  Is ParquetDataset: {isinstance(threew, type(threew))}")


# ============================================================
# 2. CREATE RESAMPLED DATASET
# ============================================================

section("[2/7] Creating ResampledParquetDataset")

print("ResamplingConfig signature:")
print(inspect.signature(ResamplingConfig))

print("\nTimeSeriesResampler signature:")
print(inspect.signature(TimeSeriesResampler))

resampled_threew = ResampledParquetDataset(
    dataset=threew,
    step_size=STEP_SIZE,
    step_method=STEP_METHOD,
)

describe_object("Resampled dataset", resampled_threew)

print("\nDataset compatibility:")
print(f"  Is ParquetDataset: {isinstance(resampled_threew, type(threew))}")
print(f"  Same number of events: {len(threew) == len(resampled_threew)}")
print(f"  Same config object: {threew.config is resampled_threew.config}")
print(f"  Same files_events object: {threew.files_events is resampled_threew.files_events}")
print(f"  Same files_events content: {threew.files_events == resampled_threew.files_events}")


# ============================================================
# 3. LOAD AND INSPECT EVENTS
# ============================================================

section("[3/7] Comparing original and resampled events")

start = time.perf_counter()
original_event = threew[EVENT_INDEX]
original_load_time = time.perf_counter() - start

start = time.perf_counter()
resampled_event = resampled_threew[EVENT_INDEX]
resampled_load_time = time.perf_counter() - start

describe_event("Original event", original_event)
describe_event("Resampled event", resampled_event)

print("\nEvent comparison:")
print(f"  Same event type: {type(original_event) is type(resampled_event)}")
print(f"  Original event is resampled event: {original_event is resampled_event}")
print(f"  Same metadata: {original_event.metadata == resampled_event.metadata}")
print(f"  Same label availability: {(original_event.label is None) == (resampled_event.label is None)}")

if original_event.label is not None:
    print(f"  Original label shape: {original_event.label.shape}")
    print(f"  Resampled label shape: {resampled_event.label.shape}")
    print(f"  Resampled label index matches signal: {resampled_event.label.index.equals(resampled_event.signal.index)}")


# ============================================================
# 4. COMPARE SIGNALS
# ============================================================

section("[4/7] Comparing original and resampled signals")

original_signal = original_event.signal
resampled_signal = resampled_event.signal

describe_signal("Original signal", original_signal)
describe_signal("Resampled signal", resampled_signal)

print("\nStructural comparison:")
print(f"  Same columns: {original_signal.columns.equals(resampled_signal.columns)}")
print(f"  Same column order: {list(original_signal.columns) == list(resampled_signal.columns)}")
print(f"  Same dtypes: {original_signal.dtypes.equals(resampled_signal.dtypes)}")
print(f"  Same index type: {type(original_signal.index) is type(resampled_signal.index)}")
print(f"  Same index name: {original_signal.index.name == resampled_signal.index.name}")

expected_index = original_signal.index[::STEP_SIZE]

if STEP_METHOD == "mean":
    truncated_length = (len(original_signal) // STEP_SIZE) * STEP_SIZE
    expected_index = original_signal.index[:truncated_length:STEP_SIZE]

print(f"  Expected index matches: {resampled_signal.index.equals(expected_index)}")

print("\nShape comparison:")
print(f"  Original:   {original_signal.shape}")
print(f"  Resampled:  {resampled_signal.shape}")

reduction = 1 - len(resampled_signal) / len(original_signal)

print(f"  Sample reduction: {reduction:.2%}")

if isinstance(original_signal.index, pd.DatetimeIndex):
    original_interval = original_signal.index.to_series().diff().median()
    resampled_interval = resampled_signal.index.to_series().diff().median()

    print("\nTemporal comparison:")
    print(f"  Original interval:  {original_interval}")
    print(f"  Resampled interval: {resampled_interval}")
    print(f"  Expected interval:  {original_interval * STEP_SIZE}")

    if STEP_METHOD == "slice":
        assert resampled_interval == original_interval * STEP_SIZE, (
            "Unexpected resampling interval."
        )


# ============================================================
# 5. COMPARE SIGNAL VALUES
# ============================================================

section("[5/7] Comparing signal values")

print("Comparing original and resampled values at selected timestamps:")

if STEP_METHOD == "slice":
    expected_values = original_signal.iloc[::STEP_SIZE]

    values_match = np.allclose(
        expected_values.to_numpy(dtype=np.float64),
        resampled_signal.to_numpy(dtype=np.float64),
        equal_nan=True,
    )

    print(f"  Values match original selected samples: {values_match}")

elif STEP_METHOD == "mean":
    print("  Mean resampling: values are expected to differ from original samples.")

print("\nFirst rows of original signal:")
print(original_signal.head())

print("\nFirst rows of resampled signal:")
print(resampled_signal.head())


# ============================================================
# 6. VERIFY ORIGINAL DATASET WAS NOT MODIFIED
# ============================================================

section("[6/7] Verifying original dataset integrity")

original_event_again = threew[EVENT_INDEX]

print(f"  Original shape before: {original_signal.shape}")
print(f"  Original shape after:  {original_event_again.signal.shape}")

print(
    "  Original values unchanged:",
    original_signal.equals(original_event_again.signal),
)

print(
    "  Original index unchanged:",
    original_signal.index.equals(original_event_again.signal.index),
)

print(
    "  Original columns unchanged:",
    original_signal.columns.equals(original_event_again.signal.columns),
)

assert original_signal.equals(original_event_again.signal), (
    "The original dataset appears to have been modified."
)


# ============================================================
# 7. PERFORMANCE BENCHMARK
# ============================================================

section("[7/7] Benchmarking loading performance")

print(f"Repeats: {BENCHMARK_REPEATS}")

original_times = measure_execution(
    lambda: threew.load_file(EVENT_INDEX)
)

resampled_times = measure_execution(
    lambda: resampled_threew.load_file(EVENT_INDEX)
)

original_median = median(original_times)
resampled_median = median(resampled_times)

print("\nExecution times:")
print(f"  Original:  {[round(t, 4) for t in original_times]} seconds")
print(f"  Resampled: {[round(t, 4) for t in resampled_times]} seconds")

print("\nMedian execution time:")
print(f"  Original:  {original_median:.4f} seconds")
print(f"  Resampled: {resampled_median:.4f} seconds")

print(f"\nResampling overhead: {resampled_median - original_median:.4f} seconds")

if original_median > 0:
    overhead_percentage = (
        (resampled_median - original_median) / original_median
    ) * 100

    print(f"Resampling overhead percentage: {overhead_percentage:.2f}%")

print("\n========== FINAL RESULT ==========")
print(f"Events: {len(resampled_threew)}")
print(f"Original shape: {original_signal.shape}")
print(f"Resampled shape: {resampled_signal.shape}")
print(f"Original interval: {original_interval}")
print(f"Resampled interval: {resampled_interval}")
print(f"Original load time: {original_load_time:.4f} seconds")
print(f"Resampled load time: {resampled_load_time:.4f} seconds")

print("\n[OK] Test completed successfully.")