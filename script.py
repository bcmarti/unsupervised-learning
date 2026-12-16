# ============================================================================
# 3W TOOLKIT — UNLABELED DATA + MOMENT
# ============================================================================

from dataset import (
    UnlabeledParquetDatasetConfig,
    UnlabeledParquetDataset,
    validate_windowed_dataset,
    separate_dataset_class,
    merge_dataset_class,
)

from resampler import ResampledParquetDataset
from trainer import MOMENTTrainer
from eval import MOMENTReconstructionEvaluator

from ThreeWToolkit.preprocessing import (
    CleanSignalsConfig,
    ImputeMissingConfig,
    NormalizeConfig,
    SequentialPreprocessingAdapterConfig,
)

from ThreeWToolkit.dataset import ParquetDatasetConfig, TransformConfig
from ThreeWToolkit.feature_extraction import WindowingConfig
import yaml
import argparse
from pathlib import Path

# ============================================================================
# CONFIGURAÇÃO DOS DADOS NÃO ROTULADOS
# ============================================================================

UNLABELED_PATH = "unlabeled_dataset_without_3w"
THREEW_PATH = "3W"
RECURSIVE = True

# Resampling exclusivo da base 3W
RESAMPLING_STEP_SIZE = 60
RESAMPLING_STEP_METHOD = "slice"

NUM_WORKERS = 0
GRADIENT_CLIP = 1.0

DEVICE = None  # None: seleção automática pelo trainer

SEED = 42

VALIDATE_WINDOWS = False

DATASET_DEBUG = False

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
args = parser.parse_args()

with args.config.open("r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

# Name of the YAML file, without extension
CONFIG_NAME = args.config.stem

# Output paths based on configuration name
SAVE_BEST_TO = f"checkpoints/{CONFIG_NAME}.pt"
OUTPUT_DIR = f"evaluation/{CONFIG_NAME}"

# Create output directories
Path("checkpoints").mkdir(parents=True, exist_ok=True)
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

SIGNAL_COLUMNS = CONFIG["signal_columns"]

IMPUTE_STRATEGY = CONFIG["preprocessing"]["impute_strategy"]
NORMALIZE_NORM = CONFIG["preprocessing"]["normalize_norm"]

WINDOW_SIZE = CONFIG["windowing"]["window_size"]
OVERLAP = CONFIG["windowing"]["overlap"]
PAD_START = CONFIG["windowing"]["pad_start"]
PAD_LAST_WINDOW = CONFIG["windowing"]["pad_last_window"]
PAD_VALUE = CONFIG["windowing"]["pad_value"]

MODEL_SIZE = CONFIG["model"]["model_size"]
MASK_RATIO = CONFIG["model"]["mask_ratio"]
HEAD_DROPOUT = CONFIG["model"]["head_dropout"]

FREEZE_EMBEDDER = CONFIG["model"]["freeze_embedder"]
FREEZE_ENCODER = CONFIG["model"]["freeze_encoder"]
FREEZE_HEAD = CONFIG["model"]["freeze_head"]

BATCH_SIZE = CONFIG["training"]["batch_size"]
EPOCHS = CONFIG["training"]["epochs"]

LEARNING_RATE = CONFIG["training"]["learning_rate"]
WEIGHT_DECAY = CONFIG["training"]["weight_decay"]

OPTIMIZER = CONFIG["training"]["optimizer"]
OPTIMIZER_KWARGS = CONFIG["training"]["optimizer_kwargs"]

SCHEDULER = CONFIG["training"]["scheduler"]
SCHEDULER_KWARGS = CONFIG["training"]["scheduler_kwargs"]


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

print("Dataset 3W para teste criado com sucesso!")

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
# DEBUG — INSPEÇÃO DOS DATASETS E LABELS
# ============================================================================

def inspect_dataset(name, dataset):
    print(f"\n{'=' * 70}")
    print(f"DATASET: {name}")
    print(f"{'=' * 70}")

    print("Tipo:", type(dataset))
    print("Quantidade de eventos:", len(dataset))

    event = dataset[0]

    print("\nTipo do primeiro evento:", type(event))

    # Atributos do objeto
    if hasattr(event, "model_fields"):
        print("Model fields:", event.model_fields.keys())

    if hasattr(event, "model_dump"):
        print("Model dump keys:", event.model_dump().keys())

    # Atributos disponíveis
    print("\nAtributos relevantes:")
    for attr in ["signal", "label", "metadata", "data"]:
        print(f"  {attr}: {hasattr(event, attr)}")

    # Sinais
    if hasattr(event, "signal"):
        print("\nSignal:")
        print("  Tipo:", type(event.signal))
        print("  Shape:", getattr(event.signal, "shape", None))
        print("  Colunas:", getattr(event.signal, "columns", None))

    # Labels
    if hasattr(event, "label"):
        print("\nLabel:")
        print("  Tipo:", type(event.label))

        if event.label is not None:
            print("  Shape:", getattr(event.label, "shape", None))
            print("  Nome:", getattr(event.label, "name", None))
            print("  Valores:")
            print(event.label.value_counts(dropna=False).head(20))
    else:
        print("\nLabel: atributo inexistente")

    # Metadados
    if hasattr(event, "metadata"):
        print("\nMetadata:")
        print(event.metadata)

def inspect_labels(dataset, name):
    print(f"\n{'=' * 60}")
    print(name)

    event = dataset[0]

    print("Signal:", type(event.signal))
    print("Signal shape:", event.signal.shape)

    print("Label:", type(event.label))

    if event.label is not None:
        print("Label shape:", event.label.shape)
        print("Label name:", event.label.name)
        print("Label counts:")
        print(event.label.value_counts(dropna=False))

    print("Metadata:", event.metadata)

if DATASET_DEBUG:
    inspect_dataset("UNLABELED", unlabeled_dataset)
    inspect_dataset("3W VALIDATION", threew_val)
    inspect_dataset("3W TEST", threew_test)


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

# ============================================================================
# 4. VALIDATION — WINDOW FORMAT FOR MOMENT
# ============================================================================

if VALIDATE_WINDOWS:

    print("\nValidando dataset de treinamento...")

    validate_windowed_dataset(
        dataset=windowed_unlabeled,
        window_size=WINDOW_SIZE,
        expected_variables=SIGNAL_COLUMNS,
    )

    print("\nValidando dataset de validação...")

    validate_windowed_dataset(
        dataset=windowed_threew_val,
        window_size=WINDOW_SIZE,
        expected_variables=SIGNAL_COLUMNS,
    )

    print("[OK] Ambos os datasets foram validados.")

if DATASET_DEBUG:
    inspect_labels(threew_test, "After resampling")
    inspect_labels(transformed_threew_test, "After preprocessing")
    inspect_labels(windowed_threew_test, "After windowing")

    breakpoint()


# ============================================================================
# 5. MOMENT TRAINER
# ============================================================================

trainer = MOMENTTrainer(
    model_size=MODEL_SIZE,
    window_size=WINDOW_SIZE,

    batch_size=BATCH_SIZE,
    epochs=EPOCHS,

    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,

    mask_ratio=MASK_RATIO,
    head_dropout=HEAD_DROPOUT,

    optimizer_name=OPTIMIZER,
    optimizer_kwargs=OPTIMIZER_KWARGS,

    scheduler_name=SCHEDULER,
    scheduler_kwargs=SCHEDULER_KWARGS,

    freeze_embedder=FREEZE_EMBEDDER,
    freeze_encoder=FREEZE_ENCODER,
    freeze_head=FREEZE_HEAD,

    num_workers=NUM_WORKERS,
    gradient_clip=GRADIENT_CLIP,

    device=DEVICE,
    seed=SEED,
)

print("[OK] MOMENTTrainer inicializado.")


# ============================================================================
# 6. TRAINING
# ============================================================================

history = trainer.fit(
    train_dataset=windowed_unlabeled,
    val_dataset=windowed_threew_val,
    save_best_to=SAVE_BEST_TO,
)

print("[OK] Treinamento finalizado.")

# ============================================================================
# 7. Evaluation
# ============================================================================

trainer.load_model_weights(SAVE_BEST_TO)

evaluator = MOMENTReconstructionEvaluator(
    trainer=trainer,
    window_size=WINDOW_SIZE,
    overlap=OVERLAP,
    pad_start=PAD_START,
    batch_size=BATCH_SIZE,
)

evaluation_results = evaluator.evaluate(
    dataset=windowed_threew_test,
    output_dir=OUTPUT_DIR,
)

print(evaluation_results["metrics"])
