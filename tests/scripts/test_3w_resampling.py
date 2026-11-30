
import inspect

import numpy as np
import pandas as pd

from ThreeWToolkit.dataset import ParquetDatasetConfig
from ThreeWToolkit.core.base_clustering import ResamplingConfig
from ThreeWToolkit.clustering import TimeSeriesResampler


# ============================================================
# CONFIGURATION
# ============================================================

THREEW_PATH = "3W"

EVENT_INDEX = 0

STEP_SIZE = 60
STEP_METHOD = "slice"

SIGNAL_COLUMNS = ['ABER-CKGL', 'ABER-CKP', 'ESTADO-DHSV', 'ESTADO-M1', 
                  'ESTADO-M2', 'ESTADO-PXO', 'ESTADO-SDV-GL', 'ESTADO-SDV-P', 
                  'ESTADO-W1', 'ESTADO-W2', 'ESTADO-XO', 'P-ANULAR', 
                  'P-JUS-BS', 'P-JUS-CKGL', 'P-JUS-CKP', 'P-MON-CKGL', 
                  'P-MON-CKP', 'P-MON-SDV-P', 'P-PDG', 'PT-P', 
                  'P-TPT', 'QBS', 'QGL', 'T-JUS-CKP', 
                  'T-MON-CKP', 'T-PDG', 'T-TPT', 'state']


# ============================================================
# LOAD DATASET
# ============================================================

print("[1/5] Carregando dataset 3W...", flush=True)

threew = ParquetDatasetConfig(
    path=THREEW_PATH,
    event_type=["real"],
    target_class=[0],
).build()

print(f"[OK] Eventos encontrados: {len(threew)}")


# ============================================================
# INSPECT EVENT
# ============================================================

print("\n[2/5] Inspecionando evento...", flush=True)

event = threew[EVENT_INDEX]
signal = event.signal.copy()

print(f"Evento: {EVENT_INDEX}")
print(f"Shape original: {signal.shape}")
print(f"Index type: {type(signal.index)}")
print(f"Index name: {signal.index.name}")
print(f"Columns: {signal.columns.tolist()}")

if not isinstance(signal.index, pd.DatetimeIndex):
    raise TypeError(
        "O índice do sinal não é DatetimeIndex. "
        "É necessário identificar a coluna de timestamp."
    )

signal = signal[SIGNAL_COLUMNS].copy()

time_deltas = signal.index.to_series().diff().dropna()

print("\nIntervalos originais:")
print(time_deltas.describe())

median_interval = time_deltas.median()

print(f"\nIntervalo mediano: {median_interval}")


# ============================================================
# VALIDATE SAMPLING INTERVAL
# ============================================================

print("\n[3/5] Verificando frequência original...", flush=True)

if median_interval != pd.Timedelta(seconds=1):
    print(
        "[ATENÇÃO] A frequência original não é exatamente 1 segundo. "
        "STEP_SIZE=60 não garante intervalos de 1 minuto."
    )
else:
    print("[OK] Frequência mediana original: 1 segundo.")


# ============================================================
# RESAMPLING WITH THREEWTOOLKIT
# ============================================================

print("\n[4/5] Aplicando TimeSeriesResampler...", flush=True)

print("ResamplingConfig:", inspect.signature(ResamplingConfig))
print("TimeSeriesResampler:", inspect.signature(TimeSeriesResampler))

resampler = TimeSeriesResampler(
    ResamplingConfig(
        step_size=STEP_SIZE,
        step_method=STEP_METHOD,
    )
)

resampled_columns = {}

for column in SIGNAL_COLUMNS:
    values = signal[column].to_numpy(dtype=np.float64)

    # O resampler do Toolkit recebe listas de séries.
    series_list = [values]

    resampler.fit(series_list)
    result = resampler.transform(series_list)

    resampled_columns[column] = np.asarray(result[0])

    print(
        f"{column}: {len(values):,} -> "
        f"{len(resampled_columns[column]):,}",
        flush=True,
    )


# ============================================================
# RECONSTRUCT DATAFRAME AND VALIDATE
# ============================================================

print("\n[5/5] Validando resultado...", flush=True)

resampled_length = len(next(iter(resampled_columns.values())))

if not all(
    len(values) == resampled_length
    for values in resampled_columns.values()
):
    raise ValueError("As variáveis resultaram em tamanhos diferentes.")

# Para step_method='slice', os timestamps correspondentes
# são selecionados usando o mesmo passo.
resampled_index = signal.index[::STEP_SIZE][:resampled_length]

resampled_signal = pd.DataFrame(
    resampled_columns,
    index=resampled_index,
)

print("\n========== RESULTADO ==========")

print(f"Shape original:   {signal.shape}")
print(f"Shape resampled:  {resampled_signal.shape}")

print("\nIntervalos após resampling:")
print(
    resampled_signal.index
    .to_series()
    .diff()
    .dropna()
    .describe()
)

print("\nPrimeiras linhas:")
print(resampled_signal.head())

print("\n[OK] Teste finalizado.")
