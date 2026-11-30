import numpy as np

export_path = "/nfs/home/victor.franco/moment_input_limpo_576.npz"  # ou o caminho completo

data = np.load(export_path, allow_pickle=True)

X = data["X"]                       # (n_janelas, window_size, n_variaveis)
file_name = data["file_name"]       # (n_janelas,)
relative_path = data["relative_path"]
window_idx = data["window_idx"]
signal_columns = data["signal_columns"]

print("X shape:", X.shape)
print("n variáveis:", len(signal_columns))
print("primeiras variáveis:", signal_columns[:5])
print("primeira janela veio de:", relative_path[0], "arquivo:", file_name[0], "window:", window_idx[0])



import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from momentfm import MOMENTPipeline
from momentfm.utils.utils import control_randomness

# =========================================================
# Configurações
# =========================================================
SEED = 13
BATCH_SIZE = 8            # cada amostra tem 14 canais -> 8 x 14 = 112 sequências por passo
MAX_EPOCHS = 30
PATIENCE = 8
LR = 1e-5
WEIGHT_DECAY = 1e-2
MAX_NORM = 5.0

# Cabeça
K_PATCHES = 8             # últimos K patches usados (8 patches = 64 pontos). Teste 4, 8, 16
PER_CHANNEL_HEAD = True   # True: um linear por sensor | False: um linear compartilhado
HEAD_DROPOUT = 0.1

# Loss: "rel_mse" (MSE dividido pelo RMS do delta de cada canal), "mse" ou "huber"
LOSS_TYPE = "rel_mse"
HUBER_DELTA = 0.5         # só para "huber" (em unidades do RMS do delta por canal)

TRAIN_RATIO = 0.7
VAL_RATIO = 0.1           # o restante (0.2) é teste
GAP_WINDOWS = 0           # se há sobreposição (stride < 576): ceil(576 / stride)

N_BOOT = 500              # reamostragens para o IC 95% do skill por sensor
USE_BF16 = True           # se o assert de "Antes do treino" falhar, mude para False

WINDOW = 576
PAST_LEN = 512
FUTURE_LEN = 64
assert PAST_LEN + FUTURE_LEN == WINDOW
FORECAST_HORIZON = FUTURE_LEN

control_randomness(seed=SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = USE_BF16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
print("device:", device, "| bf16 autocast:", use_amp)

# =========================================================
# Checagens de entrada
# =========================================================
assert isinstance(X, np.ndarray), "X precisa ser numpy.ndarray"
assert X.ndim == 3, f"Esperado X (N, T, C), veio {X.shape}"
assert X.shape[1] == WINDOW, f"Esperado janela {WINDOW}, veio {X.shape[1]}"
X = X.astype(np.float32, copy=False)
N_CHANNELS = X.shape[2]
assert np.isfinite(X).all(), "Há NaN/Inf em X; trate antes de treinar"

try:
    CHANNEL_NAMES = [str(s) for s in signal_columns]
except NameError:
    CHANNEL_NAMES = []
if len(CHANNEL_NAMES) != N_CHANNELS:
    CHANNEL_NAMES = [f"sensor_{i}" for i in range(N_CHANNELS)]
print("canais:", N_CHANNELS, CHANNEL_NAMES)

# =========================================================
# Split temporal treino / validação / teste (com gap)
# =========================================================
n = X.shape[0]
train_end = int(n * TRAIN_RATIO)
val_start = train_end + GAP_WINDOWS
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))
test_start = val_end + GAP_WINDOWS
assert val_start < val_end <= test_start < n, (
    f"Split inválido: train_end={train_end}, val=[{val_start},{val_end}), "
    f"test_start={test_start}, n={n}."
)

# =========================================================
# Normalização por canal (estatísticas só do treino)
# =========================================================
mean_c = X[:train_end].mean(axis=(0, 1), keepdims=True, dtype=np.float64)
std_c = X[:train_end].std(axis=(0, 1), keepdims=True, dtype=np.float64)
std_c = np.where(std_c < 1e-8, 1.0, std_c)
MEAN = mean_c.astype(np.float32)          # (1, 1, C)
STD = std_c.astype(np.float32)            # (1, 1, C)

X_proc = ((X - MEAN) / STD).astype(np.float32)
X_tr = X_proc[:train_end]
X_val = X_proc[val_start:val_end]
X_te = X_proc[test_start:]


def persist_mse(Xs):
    """MSE da persistência por canal, no espaço normalizado. Retorna (C,)."""
    d = Xs[:, PAST_LEN:, :] - Xs[:, PAST_LEN - 1:PAST_LEN, :]
    return (d.astype(np.float64) ** 2).mean(axis=(0, 1))


base_tr, base_val, base_te = persist_mse(X_tr), persist_mse(X_val), persist_mse(X_te)
VALID = base_tr > 1e-12     # canais com alguma variação de "último valor -> futuro" no treino

print("\nMSE da persistência por canal (espaço normalizado):")
print(pd.DataFrame({
    "canal": CHANNEL_NAMES,
    "treino": base_tr, "val": base_val, "teste": base_te,
    "val/treino": base_val / np.maximum(base_tr, 1e-20),
}).to_string(index=False, float_format=lambda v: f"{v:.3e}"))
print("canais sem variação no treino (ignorados na loss/early stopping):",
      [CHANNEL_NAMES[i] for i in range(N_CHANNELS) if not VALID[i]])


# =========================================================
# Dataset
# =========================================================
class ForecastWindowDataset(Dataset):
    def __init__(self, Xs):
        self.X = torch.from_numpy(np.ascontiguousarray(Xs))   # sem cópia extra
        self.mask = torch.ones(PAST_LEN, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        w = self.X[idx]                                   # (576, C)
        return w[:PAST_LEN], w[PAST_LEN:PAST_LEN + FUTURE_LEN], self.mask


train_loader = DataLoader(ForecastWindowDataset(X_tr), batch_size=BATCH_SIZE,
                          shuffle=True, drop_last=False, num_workers=0)
val_loader = DataLoader(ForecastWindowDataset(X_val), batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)
test_loader = DataLoader(ForecastWindowDataset(X_te), batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)
print(f"\ntrain: {len(X_tr)} | val: {len(X_val)} | test: {len(X_te)}")


# =========================================================
# Cabeça: últimos K patches, um linear por canal (ou compartilhado)
# Entrada: (B, C, n_patches, d_model) | Saída: (B, C, horizonte)
# Nasce zerada => começa exatamente na persistência
# =========================================================
class LastKPatchHead(nn.Module):
    def __init__(self, d_model, horizon, n_channels, k=8, dropout=0.1, per_channel=True):
        super().__init__()
        self.k, self.per_channel = k, per_channel
        self.dropout = nn.Dropout(dropout)
        feat = d_model * k
        if per_channel:
            self.weight = nn.Parameter(torch.zeros(n_channels, feat, horizon))
            self.bias = nn.Parameter(torch.zeros(n_channels, horizon))
        else:
            self.linear = nn.Linear(feat, horizon)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.linear.bias)

    def forward(self, x, input_mask=None):
        x = x[:, :, -self.k:, :].flatten(start_dim=-2)    # (B, C, k*D)
        x = self.dropout(x)
        if self.per_channel:
            return torch.einsum("bcf,cfh->bch", x, self.weight) + self.bias.unsqueeze(0)
        return self.linear(x)


# =========================================================
# Modelo
# =========================================================
model = MOMENTPipeline.from_pretrained(
    "AutonLab/MOMENT-1-small",
    model_kwargs={
        "task_name": "forecasting",
        "forecast_horizon": FORECAST_HORIZON,
        "head_dropout": 0.1,
        "weight_decay": 0,
        "freeze_encoder": True,
        "freeze_embedder": True,
        "freeze_head": False,
    },
)
model.init()
d_model = model.config.d_model
assert K_PATCHES <= PAST_LEN // model.config.patch_len, "K_PATCHES maior que o nº de patches"
model.head = LastKPatchHead(d_model, FORECAST_HORIZON, N_CHANNELS,
                            k=K_PATCHES, dropout=HEAD_DROPOUT, per_channel=PER_CHANNEL_HEAD)
model = model.to(device)

for p in model.parameters():
    p.requires_grad = False
for p in model.head.parameters():
    p.requires_grad = True

print("\ntask_name:", model.task_name)
print("head:", type(model.head).__name__, "| per_channel:", PER_CHANNEL_HEAD)
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
expected = (N_CHANNELS if PER_CHANNEL_HEAD else 1) * (d_model * K_PATCHES * FORECAST_HORIZON + FORECAST_HORIZON)
print("parâmetros treináveis:", n_trainable, "| esperado:", expected)
assert n_trainable == expected

trainable_params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
total_steps = len(train_loader) * MAX_EPOCHS
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

# Escala por canal para a loss (RMS do delta da persistência no treino)
CH_SCALE = torch.tensor(np.sqrt(np.where(VALID, base_tr, 1.0)),
                        dtype=torch.float32, device=device).view(1, N_CHANNELS, 1)
CH_W = torch.tensor(VALID.astype(np.float32), device=device)          # (C,)


def compute_loss(pred, y):
    """pred, y: (B, C, 64) no espaço normalizado e relativo ao último valor."""
    if LOSS_TYPE == "mse":
        return torch.mean((pred - y) ** 2)
    ps, ys = pred / CH_SCALE, y / CH_SCALE
    if LOSS_TYPE == "rel_mse":
        l = (ps - ys) ** 2
    elif LOSS_TYPE == "huber":
        l = F.huber_loss(ps, ys, delta=HUBER_DELTA, reduction="none")
    else:
        raise ValueError(f"LOSS_TYPE inválido: {LOSS_TYPE}")
    per_ch = l.mean(dim=(0, 2))                                         # (C,)
    return (per_ch * CH_W).sum() / CH_W.sum()


# =========================================================
# Funções auxiliares
# =========================================================
def set_train_mode():
    model.eval()          # encoder/embedder sem dropout
    model.head.train()    # só a cabeça com dropout


def prepare_batch(past, future, input_mask):
    """past: (B, 512, C), future: (B, 64, C). Centraliza cada canal no último valor."""
    past = past.float().to(device)
    future = future.float().to(device)
    input_mask = input_mask.to(device)
    last = past[:, -1:, :]                                    # (B, 1, C)
    x_rel = (past - last).permute(0, 2, 1)                    # (B, C, 512)
    y_rel = (future - last).permute(0, 2, 1)                  # (B, C, 64)
    return x_rel, y_rel, input_mask, last


def model_forward(x_rel, input_mask):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        out = model.forecast(x_enc=x_rel, input_mask=input_mask).forecast
    out = out.float()
    ctx_mean = x_rel.mean(dim=-1, keepdim=True)               # (B, C, 1): média que o RevIN devolve
    return out - ctx_mean


@torch.no_grad()
def eval_model_mse(loader):
    """MSE do modelo por canal (C,), espaço normalizado, delta vs último valor."""
    model.eval()
    se = torch.zeros(N_CHANNELS, device=device, dtype=torch.float64)
    cnt = 0
    for past, future, mask in loader:
        x_rel, y_rel, mask, _ = prepare_batch(past, future, mask)
        pred = model_forward(x_rel, mask)
        se += ((pred - y_rel) ** 2).double().sum(dim=(0, 2))
        cnt += y_rel.shape[0] * y_rel.shape[2]
    return (se / cnt).cpu().numpy()


def rel_score(mse_m, mse_b):
    """MSE relativo médio por canal (1.0 = persistência; menor é melhor)."""
    ok = VALID & (mse_b > 1e-12)
    return float(np.mean(mse_m[ok] / mse_b[ok])), int(np.sum(mse_m[ok] < mse_b[ok])), int(ok.sum())


@torch.no_grad()
def predict(loader):
    """Retorna verdade, modelo e persistência no espaço normalizado, (N, 64, C)."""
    model.eval()
    ys, ms, bs = [], [], []
    for past, future, mask in loader:
        x_rel, y_rel, mask, last = prepare_batch(past, future, mask)
        pred_rel = model_forward(x_rel, mask)
        ms.append((pred_rel.permute(0, 2, 1) + last).cpu().numpy())
        bs.append(last.expand(-1, FUTURE_LEN, -1).cpu().numpy())
        ys.append(future.numpy())
    return np.concatenate(ys), np.concatenate(ms), np.concatenate(bs)


def ridge_all_channels(Xtr, Xval, Xte, alphas):
    """Ridge univariado por canal (512 -> 64, sobre o delta). Alpha escolhido na validação."""
    out = np.zeros((len(Xte), FUTURE_LEN, N_CHANNELS), dtype=np.float32)
    chosen = []

    def feats(Xs, c):
        last = Xs[:, PAST_LEN - 1:PAST_LEN, c]
        A = (Xs[:, :PAST_LEN, c] - last).astype(np.float64)
        Y = (Xs[:, PAST_LEN:, c] - last).astype(np.float64)
        return A, Y, last

    for c in range(N_CHANNELS):
        A, Y, _ = feats(Xtr, c)
        Av, Yv, _ = feats(Xval, c)
        At, _, lt = feats(Xte, c)
        mA, mY = A.mean(0), Y.mean(0)
        Ac, Yc = A - mA, Y - mY
        G, Bm = Ac.T @ Ac, Ac.T @ Yc
        best_v, best_W, best_a = np.inf, None, None
        for a in alphas:
            W = np.linalg.solve(G + a * np.eye(PAST_LEN), Bm)
            v = np.mean((Yv - ((Av - mA) @ W + mY)) ** 2)
            if v < best_v:
                best_v, best_W, best_a = v, W, a
        out[:, :, c] = ((At - mA) @ best_W + mY + lt).astype(np.float32)
        chosen.append(best_a)
    return out, chosen


# =========================================================
# Diagnóstico antes do treino
# =========================================================
past_d, fut_d, mask_d = next(iter(train_loader))
x_d, y_d, m_d, _ = prepare_batch(past_d, fut_d, mask_d)
with torch.no_grad():
    out_d = model_forward(x_d, m_d)
print("\nDEBUG input:", tuple(x_d.shape), "| pred:", tuple(out_d.shape), "| target:", tuple(y_d.shape))
assert out_d.shape == y_d.shape
print("DEBUG max |saída| por canal com cabeça zerada (esperado ~0):",
      np.round(out_d.abs().amax(dim=(0, 2)).cpu().numpy(), 6))

val_m0 = eval_model_mse(val_loader)
score0, wins0, nvalid0 = rel_score(val_m0, base_val)
print(f"Antes do treino | MSE relativo médio na validação: {score0:.6f} (esperado 1.0)")
assert abs(score0 - 1.0) <= 1e-3, \
    "Cabeça zerada não reproduz a persistência: rode com USE_BF16=False ou confira o RevIN"

# =========================================================
# Treino com early stopping (pelo MSE relativo médio por canal)
# =========================================================
best_score = score0
best_state = copy.deepcopy(model.head.state_dict())
bad_epochs = 0

for epoch in range(MAX_EPOCHS):
    set_train_mode()
    tr_losses, tr_refs = [], []

    for past, future, mask in tqdm(train_loader, desc=f"Train {epoch+1}/{MAX_EPOCHS}"):
        x_rel, y_rel, mask, _ = prepare_batch(past, future, mask)
        optimizer.zero_grad(set_to_none=True)
        pred = model_forward(x_rel, mask)
        loss = compute_loss(pred, y_rel)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, MAX_NORM)
        optimizer.step()
        scheduler.step()
        tr_losses.append(loss.item())
        with torch.no_grad():
            tr_refs.append(compute_loss(torch.zeros_like(y_rel), y_rel).item())

    val_m = eval_model_mse(val_loader)
    score, wins, nvalid = rel_score(val_m, base_val)
    print(f"Epoch {epoch+1}/{MAX_EPOCHS} | LR: {scheduler.get_last_lr()[0]:.2e} | "
          f"Train loss: {np.mean(tr_losses):.5f} (persist. {np.mean(tr_refs):.5f}) | "
          f"Val MSE rel.: {score:.4f} | Skill val médio: {1 - score:+.4f} | "
          f"sensores melhores que a persistência: {wins}/{nvalid}")

    if score < best_score - 1e-6:
        best_score = score
        best_state = copy.deepcopy(model.head.state_dict())
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping.")
            break

model.head.load_state_dict(best_state)
print(f"Melhor MSE relativo na validação: {best_score:.4f} | skill médio: {1 - best_score:+.4f}")

# =========================================================
# Avaliação final no teste
# =========================================================
y_n, m_n, b_n = predict(test_loader)                      # (N, 64, C) normalizados
ALPHAS = [1e-1, 1, 10, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]
r_n, ridge_alphas = ridge_all_channels(X_tr, X_val, X_te, ALPHAS)
print("\nAlpha do Ridge por canal:", dict(zip(CHANNEL_NAMES, ridge_alphas)))
if any(a == ALPHAS[-1] for a in ridge_alphas):
    print("Atenção: algum alpha ficou no limite superior da grade (quase nenhum sinal linear).")

std_v = STD.reshape(-1).astype(np.float64)               # (C,)


def chan_metrics(pred):
    mse_n = ((y_n - pred) ** 2).mean(axis=(0, 1)).astype(np.float64)
    mae_n = np.abs(y_n - pred).mean(axis=(0, 1)).astype(np.float64)
    return mse_n, mae_n


mse_m_n, mae_m_n = chan_metrics(m_n)
mse_b_n, mae_b_n = chan_metrics(b_n)
mse_r_n, mae_r_n = chan_metrics(r_n)
mse_m, mse_b, mse_r = mse_m_n * std_v ** 2, mse_b_n * std_v ** 2, mse_r_n * std_v ** 2   # unidades originais
mae_m, mae_b, mae_r = mae_m_n * std_v, mae_b_n * std_v, mae_r_n * std_v


def skill(m, b):
    return np.where(b > 0, 1 - m / np.where(b > 0, b, 1), np.nan)


sk_model, sk_ridge = skill(mse_m_n, mse_b_n), skill(mse_r_n, mse_b_n)   # igual em qualquer escala

# Bootstrap por janela (IC 95% do skill por sensor). Janelas sobrepostas => IC otimista.
se_m_w = ((y_n - m_n) ** 2).mean(axis=1).astype(np.float64)   # (N, C)
se_b_w = ((y_n - b_n) ** 2).mean(axis=1).astype(np.float64)
rng = np.random.default_rng(SEED)
Nte = len(y_n)
boots = np.empty((N_BOOT, N_CHANNELS))
for i in range(N_BOOT):
    idx = rng.integers(0, Nte, Nte)
    num, den = se_m_w[idx].sum(0), se_b_w[idx].sum(0)
    boots[i] = np.where(den > 0, 1 - num / np.where(den > 0, den, 1), np.nan)
lo, hi = np.nanpercentile(boots, 2.5, axis=0), np.nanpercentile(boots, 97.5, axis=0)
macro_boot = np.nanmean(boots[:, VALID & (mse_b_n > 0)], axis=1)

results = pd.DataFrame({
    "sensor": CHANNEL_NAMES,
    "MSE_modelo": mse_m, "MSE_pers": mse_b, "MSE_ridge": mse_r,
    "skill_modelo": sk_model, "IC95_lo": lo, "IC95_hi": hi,
    "skill_ridge": sk_ridge,
    "MAE_modelo": mae_m, "MAE_pers": mae_b, "MAE_ridge": mae_r,
})
pd.set_option("display.width", 220)
print("\n=== TESTE POR SENSOR (unidades originais; skill = 1 - MSE_modelo/MSE_persistência) ===")
print(results.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
# results.to_csv("resultados_por_sensor.csv", index=False)   # opcional

# ---------- Conjunto ----------
ok = VALID & (mse_b_n > 0)
print("\n=== TESTE: CONJUNTO DOS SENSORES ===")
for nome, mm, bb, rr in [
    ("MSE agregado, unidades originais (sensores de maior escala dominam)", mse_m, mse_b, mse_r),
    ("MSE agregado, espaço normalizado (cada sensor com peso pela sua variância)", mse_m_n, mse_b_n, mse_r_n),
]:
    print(f"{nome}\n   modelo: {mm.mean():.6g} | persistência: {bb.mean():.6g} | ridge: {rr.mean():.6g}"
          f" | skill modelo: {1 - mm.mean() / bb.mean():+.4f} | skill ridge: {1 - rr.mean() / bb.mean():+.4f}")
print(f"Skill médio por sensor (macro): modelo {np.nanmean(sk_model[ok]):+.4f} "
      f"[IC95 {np.percentile(macro_boot, 2.5):+.4f}, {np.percentile(macro_boot, 97.5):+.4f}] | "
      f"ridge {np.nanmean(sk_ridge[ok]):+.4f}")
print(f"Skill mediano por sensor: modelo {np.nanmedian(sk_model[ok]):+.4f} | ridge {np.nanmedian(sk_ridge[ok]):+.4f}")
print(f"Sensores em que o modelo vence a persistência em MSE: {int(np.sum(sk_model[ok] > 0))}/{int(ok.sum())}"
      f" | em MAE: {int(np.sum(mae_m[ok] < mae_b[ok]))}/{int(ok.sum())}")
print(f"Sensores em que o Ridge vence a persistência em MSE: {int(np.sum(sk_ridge[ok] > 0))}/{int(ok.sum())}")
print(f"Sensores com IC95 do modelo inteiramente acima de 0: {int(np.sum(lo[ok] > 0))}/{int(ok.sum())}")

# ---------- Por passo do horizonte (média por sensor do MSE relativo) ----------
step_m = ((y_n - m_n) ** 2).mean(axis=0)                  # (64, C)
step_b = ((y_n - b_n) ** 2).mean(axis=0)
ratio = np.where(step_b > 0, step_m / np.where(step_b > 0, step_b, 1), np.nan)
ratio_step = np.nanmean(ratio[:, ok], axis=1)
print("\nMSE relativo médio por passo (modelo / persistência; < 1 = modelo melhor):")
for s in [1, 8, 16, 32, 48, 64]:
    print(f"  passo {s:>2}: {ratio_step[s-1]:.4f}")
