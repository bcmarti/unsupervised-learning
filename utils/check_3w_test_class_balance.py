from collections import Counter

import pandas as pd

from ThreeWToolkit.dataset import ParquetDatasetConfig

THREEW_PATH = "../3W"

threew = ParquetDatasetConfig(
    path=THREEW_PATH,
    event_type=["real"],
    target_class=[1, 2, 3, 4, 5, 6, 7, 8, 9],
    columns=None
).build()

# Classes que queremos contabilizar
classes = list(range(10)) + list(range(101, 110))

# Contadores
class_counts = Counter()
null_count = 0
n_events = 0

for event in threew:
    n_events += 1

    labels = event.label

    # Contagem dos rótulos não nulos
    counts = labels.value_counts()

    class_counts.update({
        int(label): int(count)
        for label, count in counts.items()
    })

    # Contagem de rótulos nulos
    null_count += int(labels.isna().sum())

# Monta tabela incluindo classes com contagem zero
results = pd.DataFrame({
    "class": classes,
    "annotations": [class_counts[c] for c in classes]
})

results["percentage"] = (
    results["annotations"] / results["annotations"].sum() * 100
)

print(f"Total de eventos carregados: {n_events}")
print(f"Total de anotações nulas: {null_count}")
print(f"Total de anotações classificadas: {results['annotations'].sum()}")

print(results)