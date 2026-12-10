# ============================================================================
# 3W TOOLKIT — UNLABELED DATA + MOMENT
# ============================================================================
import numpy as np

from dataset import (
    UnlabeledParquetDatasetConfig,
    UnlabeledParquetDataset,
    validate_windowed_dataset,
    separate_dataset_class,
    merge_dataset_class,
)

from resampler import ResampledParquetDataset
from trainer import MOMENTTrainer

from ThreeWToolkit.preprocessing import (
    CleanSignalsConfig,
    ImputeMissingConfig,
    NormalizeConfig,
    SequentialPreprocessingAdapterConfig,
)

from ThreeWToolkit.core import DatasetOutputs
from ThreeWToolkit.dataset import ParquetDatasetConfig, TransformConfig
from ThreeWToolkit.feature_extraction import WindowingConfig

# ============================================================================
# CONFIGURAÇÃO DOS DADOS NÃO ROTULADOS
# ============================================================================

UNLABELED_PATH = "../../unlabeled_dataset_without_3w"
THREEW_PATH = "../../3W"

SIGNAL_COLUMNS = ['ABER-CKGL', 'ABER-CKP', 'ESTADO-DHSV', 'ESTADO-M1', 
                  'ESTADO-M2', 'ESTADO-PXO', 'ESTADO-SDV-GL', 'ESTADO-SDV-P', 
                  'ESTADO-W1', 'ESTADO-W2', 'ESTADO-XO', 'P-ANULAR', 
                  'P-JUS-BS', 'P-JUS-CKGL', 'P-JUS-CKP', 'P-MON-CKGL', 
                  'P-MON-CKP', 'P-MON-SDV-P', 'P-PDG', 'PT-P', 
                  'P-TPT', 'QBS', 'QGL', 'T-JUS-CKP', 
                  'T-MON-CKP', 'T-PDG', 'T-TPT']
RECURSIVE = True

# Resampling exclusivo da base 3W
RESAMPLING_STEP_SIZE = 60
RESAMPLING_STEP_METHOD = "slice"

IMPUTE_STRATEGY = "mean"
NORMALIZE_NORM = "l2"

WINDOW_SIZE = 128
OVERLAP = 0.5
PAD_START = True
PAD_LAST_WINDOW = False
PAD_VALUE = 0.0

VALIDATE_WINDOWS = False

DATASET_DEBUG = False

# ============================================================================
# CONFIGURAÇÃO DO MOMENT TRAINER
# ============================================================================

MODEL_SIZE = "small"

BATCH_SIZE = 8
EPOCHS = 2

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5

MASK_RATIO = 0.3
HEAD_DROPOUT = 0.1

OPTIMIZER = "AdamW"
OPTIMIZER_KWARGS = {}

SCHEDULER = None
SCHEDULER_KWARGS = {}

FREEZE_EMBEDDER = True
FREEZE_ENCODER = True
FREEZE_HEAD = False

NUM_WORKERS = 0
GRADIENT_CLIP = 1.0

DEVICE = None  # None: seleção automática pelo trainer

SEED = 42

SAVE_BEST_TO = "checkpoints/moment_best.pt"


# ============================================================================
# 1. LEITURA DOS DATASETS
# ============================================================================

config = UnlabeledParquetDatasetConfig(
    path=UNLABELED_PATH,
    columns=SIGNAL_COLUMNS,
    recursive=RECURSIVE,
)

unlabeled_dataset = UnlabeledParquetDataset(config)

print("Dataset não-rotulado criado com sucesso!")

print(f"Pasta: {unlabeled_dataset.root.resolve()}")
print(f"Quantidade de arquivos Parquet: {len(unlabeled_dataset)}")

threew_val = ParquetDatasetConfig(path=THREEW_PATH,
                              event_type=["real"],
                              target_class=[0],
                              columns=SIGNAL_COLUMNS).build()

print("Dataset 3W para validação criado com sucesso!")

threew_test = ParquetDatasetConfig(path=THREEW_PATH,
                              event_type=["real"],
                              target_class=[1,2,3,4,5,6,7,8,9],
                              target_column="state",
                              columns=SIGNAL_COLUMNS + ["class"]).build()

# Aplicar resampling
threew_val = ResampledParquetDataset(
    dataset=threew_val,
    step_size=60,
    step_method="slice",
)

print("Dataset 3W para validação reamostrado para 1 minuto.")

threew_test = ResampledParquetDataset(
    dataset=threew_test,
    step_size=60,
    step_method="slice",
)

print("Dataset 3W para teste reamostrado para 1 minuto.")

threew_test_signals, threew_test_classes = separate_dataset_class(
    threew_test
)

# ============================================================================
# 2. PRÉ-PROCESSAMENTO
# ============================================================================

pipeline = SequentialPreprocessingAdapterConfig(
    steps=[
        CleanSignalsConfig(),
        ImputeMissingConfig(
            strategy=IMPUTE_STRATEGY
        ),
        NormalizeConfig(
            norm=NORMALIZE_NORM
        ),
    ]
)

transformer = TransformConfig(
    pre_processing=pipeline
).build()


# Fit SOMENTE na base não rotulada
transformer.fit(unlabeled_dataset)

# Transform da base de treinamento
transformed_unlabeled = transformer.transform(
    unlabeled_dataset
)

transformed_threew_val = transformer.transform(
    threew_val
)

transformed_threew_test = transformer.transform(
    threew_test_signals
)

print("[OK] Pré-processamento aplicado às três bases.")

transformed_threew_test = merge_dataset_class(
    transformed_threew_test,
    threew_test_classes,
)
print(transformed_threew_test[0].signal)

original_class = threew_test[0].signal["class"]
reconstructed_class = transformed_threew_test[0].signal["class"]

print("Original:")
print(original_class.value_counts(dropna=False).sort_index())

print("\nReconstructed:")
print(reconstructed_class.value_counts(dropna=False).sort_index())

print("\nValidation:")
print(
    "Identical class values:",
    original_class.equals(reconstructed_class)
)

print(
    "Identical index:",
    original_class.index.equals(reconstructed_class.index)
)

# ============================================================================
# 3. WINDOWING
# ============================================================================

windowing_transformer = TransformConfig(
    feature_extraction=WindowingConfig(
        window_size=WINDOW_SIZE,
        overlap=OVERLAP,
        pad_last_window=PAD_LAST_WINDOW,
        pad_start=PAD_START,
        pad_value=PAD_VALUE,
    )
).build()


# Fit SOMENTE na base de treinamento
windowing_transformer.fit(
    transformed_unlabeled
)

# Windowing da base de treinamento
windowed_unlabeled = windowing_transformer.transform(
    transformed_unlabeled
)

# Windowing da base de validação
windowed_threew_val = windowing_transformer.transform(
    transformed_threew_val
)

# Windowing da base de teste
windowed_threew_test = windowing_transformer.transform(
    transformed_threew_test
)

print("[OK] Windowing aplicado às três bases.")

#--------------
import pandas as pd
event = windowed_threew_test[0]

# Selecionar a primeira janela
window_id = 0

first_window = event.signal.xs(
    window_id,
    level="window",
)

print("=" * 70)
print(f"FIRST WINDOW — ID: {window_id}")
print("=" * 70)

print("Shape:", first_window.shape)
print("Variables:", first_window.index.tolist())

# Extrair class
class_values = first_window.loc["class"]

print("\nClass distribution:")
print(class_values.value_counts(dropna=False).sort_index())

# Extrair somente os sinais
signal_values = first_window.drop(index="class")

print("\nSignals:")
print("Shape:", signal_values.shape)
print(signal_values)

# Visualização alternativa: timesteps nas linhas
print("\nSignals transposed:")
print(signal_values.T)

num_windows = event.signal.index.get_level_values(
    "window"
).nunique()

variables = event.signal.index.get_level_values(
    "variable"
).unique()

checks = {
    "19 variables per window":
        len(variables) == 19,

    "Class is present":
        "class" in variables,

    "18 signal variables":
        len(variables) - 1 == 18,

    "128 timesteps per window":
        event.signal.shape[1] == WINDOW_SIZE,

    "17 windows in event":
        num_windows == len(event.label),
}

print("\nWindow validation:")

for name, result in checks.items():
    print(f"{'[OK]' if result else '[FAIL]'} {name}")

assert all(checks.values())

event = windowed_threew_test[0]

print("=" * 80)
print("CLASS DISTRIBUTION PER WINDOW")
print("=" * 80)

window_ids = event.signal.index.get_level_values("window").unique()

for window_id in window_ids:
    window = event.signal.xs(window_id, level="window")

    class_values = window.loc["class"]

    print(f"\nWindow {window_id}")
    print(class_values.value_counts(dropna=False).sort_index())

for window_id in window_ids:
    window = event.signal.xs(window_id, level="window")
    class_values = window.loc["class"]

    nonzero_classes = class_values[
        class_values.notna() & (class_values != 0)
    ]

    if not nonzero_classes.empty:
        print(f"\nFirst window containing anomaly/transient: {window_id}")

        print("\nClass distribution:")
        print(class_values.value_counts(dropna=False).sort_index())

        print("\nClass sequence:")
        print(class_values.to_list())

        break

event = threew_test[0]

windowed_event = windowed_threew_test[0]

original_class = event.signal["class"]

window_size = WINDOW_SIZE
step = int(WINDOW_SIZE * (1 - OVERLAP))
padding_start = WINDOW_SIZE - 1 if PAD_START else 0

for window_id in range(len(windowed_event.label)):
    start = window_id * step - padding_start
    end = start + window_size

    print(
        f"Window {window_id:02d}: "
        f"original indices [{start}, {end})"
    )