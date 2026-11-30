# ============================================================================
# 3W TOOLKIT — UNLABELED DATA + MOMENT
# ============================================================================

from dataset import (
    UnlabeledParquetDatasetConfig,
    UnlabeledParquetDataset,
    validate_windowed_dataset,
)

from resampler import ResampledParquetDataset
from trainer import MOMENTTrainer

from ThreeWToolkit.preprocessing import (
    CleanSignalsConfig,
    ImputeMissingConfig,
    NormalizeConfig,
    SequentialPreprocessingAdapterConfig,
)

from ThreeWToolkit.dataset import ParquetDatasetConfig, TransformConfig
from ThreeWToolkit.feature_extraction import WindowingConfig

# ============================================================================
# CONFIGURAÇÃO DOS DADOS NÃO ROTULADOS
# ============================================================================

UNLABELED_PATH = "unlabeled_dataset_without_3w"
THREEW_PATH = "3W"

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
PAD_LAST_WINDOW = False
PAD_VALUE = 0.0

VALIDATE_WINDOWS = False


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

# Trocar depois para usar apenas parte dos eventos na validação
threew = ParquetDatasetConfig(path=THREEW_PATH,
                              event_type=["real"],
                              target_class=[0],
                              columns=SIGNAL_COLUMNS).build()

print("Dataset 3W criado com sucesso!")

# Aplicar resampling
threew = ResampledParquetDataset(
    dataset=threew,
    step_size=60,
    step_method="slice",
)

print("Dataset 3W reamostrado para 1 minuto.")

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

transformed_threew = transformer.transform(
    threew
)

print("[OK] Pré-processamento aplicado às duas bases.")

# ============================================================================
# 3. WINDOWING
# ============================================================================

windowing_transformer = TransformConfig(
    feature_extraction=WindowingConfig(
        window_size=WINDOW_SIZE,
        overlap=OVERLAP,
        pad_last_window=PAD_LAST_WINDOW,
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
windowed_threew = windowing_transformer.transform(
    transformed_threew
)

print("[OK] Windowing aplicado às duas bases.")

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
        dataset=windowed_threew,
        window_size=WINDOW_SIZE,
        expected_variables=SIGNAL_COLUMNS,
    )

    print("[OK] Ambos os datasets foram validados.")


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
    val_dataset=windowed_threew,
    save_best_to=SAVE_BEST_TO,
)

print("[OK] Treinamento finalizado.")
