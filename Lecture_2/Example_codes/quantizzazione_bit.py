"""
QUANTIZZAZIONE: QUANTI BIT SERVONO?
===================================
Un unico studio che parte dal modello float32 e scende di precisione:

        FP32  ->  INT16  ->  INT8  ->  INT6  ->  INT4  ->  INT2

Per ogni numero di bit misuriamo l'accuratezza sul test in tre casi:
  - solo i PESI quantizzati            (attivazioni in float32)
  - solo le ATTIVAZIONI quantizzate    (pesi in float32)
  - PESI + ATTIVAZIONI quantizzati     (la rete come girerebbe su un chip)

Calibrazione: 500 immagini di train con lo stesso preprocessing del training;
pesi simmetrici per-canale, attivazioni asimmetriche (fake quantization: i conti restano in float).

Figure in figure/bit_*.png
  bit_1_accuratezza.png          accuratezza e memoria per ogni precisione
  bit_2_pesi.png                 come i pesi finiscono sui livelli disponibili
  bit_3_funzioni_attivazione.png ReLU, SiLU, sigmoide, tanh quantizzate (scalini)
  bit_4_relu_rete.png            la ReLU vera di conv1 alle diverse precisioni
  bit_5_feature_map.png          cosa "vede" il primo strato a ogni precisione
  bit_6_predizioni.png           accuratezza per cifra ed esempi di errori

Richiede tinycnn.pt (creato da training_stop_overfitting.py, o quello già incluso).
Uso:  python quantizzazione_bit.py
"""

# %% ======================================================= IMPOSTAZIONI
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).parent
FIG = HERE / "figure"
FIG.mkdir(exist_ok=True)
SEED = 0
N_CALIB = 500
BITS = [16, 8, 6, 4, 2]                 # precisioni studiate (oltre a FP32)
BITS_ZOOM = [8, 6, 4, 2]                # quelle mostrate nei grafici "a scalini"
torch.manual_seed(SEED)

BLUE, ORANGE, RED, GREEN, PURPLE, GREY = "#2563EB", "#EA580C", "#DC2626", "#16A34A", "#7C3AED", "#6B7280"
# un colore per precisione: dal blu (tanti bit) al rosso (pochi bit)
PREC_COLOR = {32: BLUE, 16: "#0891B2", 8: GREEN, 6: "#CA8A04", 4: ORANGE, 2: RED}
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"  -> figura salvata: figure/{name}")


def label(b):
    return "FP32" if b == 32 else f"INT{b}"


# %% ======================================================= MODELLO E DATI
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.0), nn.Linear(16 * 7 * 7, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


model = TinyCNN()
model.load_state_dict(torch.load(HERE / "tinycnn.pt"))
model.eval()

normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_set = datasets.MNIST(HERE / "data", train=True, download=True, transform=normalize)
test_set = datasets.MNIST(HERE / "data", train=False, download=True, transform=normalize)
test_x, test_y = next(iter(DataLoader(test_set, batch_size=len(test_set))))

perm = torch.randperm(60_000, generator=torch.Generator().manual_seed(SEED))
calib_x = torch.stack([train_set[i][0] for i in perm[:N_CALIB].tolist()])

LAYERS = [model.features[0], model.features[3], model.classifier[2]]   # conv1, conv2, fc


# %% ======================================================= STRUMENTI DI QUANTIZZAZIONE
#   x ≈ scala * (q - zero_point)
def quantize(x, scale, zp, qmin, qmax):
    return torch.clamp(torch.round(x / scale) + zp, qmin, qmax)


def fake_quant(x, p):
    if p is None:                                   # None = lascia in float32
        return x
    scale, zp, qmin, qmax = p
    return scale * (quantize(x, scale, zp, qmin, qmax) - zp)


def weight_params(w, bits):
    """Pesi: simmetrica per-canale, interi -(2^(b-1)-1) .. 2^(b-1)-1, zero_point 0."""
    qmax = 2 ** (bits - 1) - 1                      # a 2 bit: solo -1, 0, +1
    max_abs = w.abs().flatten(1).max(1).values.view(-1, *[1] * (w.dim() - 1))
    return max_abs / qmax, 0, -qmax, qmax


def act_params(lo, hi, bits):
    """Attivazioni: asimmetrica, interi 0 .. 2^b - 1."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)             # lo 0 deve essere rappresentabile esattamente
    n = 2 ** bits - 1
    scale = (hi - lo) / n
    return scale, int(round(-lo / scale)), 0, n


@torch.no_grad()
def collect(images):
    """Uscite di ogni strato (e l'ingresso della prima ReLU) per le immagini date."""
    out = {"input": images}
    points = {"pre_relu1": model.features[0], "relu1": model.features[1],
              "relu2": model.features[4], "logits": model.classifier[2]}
    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: out.__setitem__(n, o))
             for n, m in points.items()]
    model(images)
    for h in hooks:
        h.remove()
    return out


calib = collect(calib_x)
RANGES = {n: (v.min().item(), v.max().item()) for n, v in calib.items()}


def make_forward(w_bits=None, a_bits=None):
    """Rete simulata: w_bits / a_bits = bit di pesi / attivazioni (None = float32)."""
    W = [fake_quant(l.weight.detach(), weight_params(l.weight.detach(), w_bits) if w_bits else None)
         for l in LAYERS]
    B = [l.bias.detach() for l in LAYERS]
    A = {n: act_params(*RANGES[n], a_bits) if a_bits else None
         for n in ("input", "relu1", "relu2", "logits")}

    @torch.no_grad()
    def forward(x):
        x = fake_quant(x, A["input"])
        x = F.max_pool2d(fake_quant(F.relu(F.conv2d(x, W[0], B[0], padding=1)), A["relu1"]), 2)
        x = F.max_pool2d(fake_quant(F.relu(F.conv2d(x, W[1], B[1], padding=1)), A["relu2"]), 2)
        return fake_quant(F.linear(x.flatten(1), W[2], B[2]), A["logits"])
    return forward


@torch.no_grad()
def predict(fwd):
    return fwd(test_x).argmax(1)


def acc(pred):
    return (pred == test_y).float().mean().item()


# %% ======================================================= 1. SCANSIONE DEI BIT
print("=== ACCURATEZZA PER NUMERO DI BIT ===")
pred_fp32 = predict(model)
acc_fp32 = acc(pred_fp32)
results = {"FP32": {"pesi": acc_fp32, "attivazioni": acc_fp32, "entrambi": acc_fp32, "accordo": 1.0}}
preds = {32: pred_fp32}
print(f"{'precisione':10s} | {'livelli':>7s} | {'solo pesi':>9s} | {'solo attiv.':>11s} | "
      f"{'pesi+attiv.':>11s} | uguale a FP32")
print(f"{'FP32':10s} | {'-':>7s} | {acc_fp32:9.2%} | {acc_fp32:11.2%} | {acc_fp32:11.2%} | 100.00%")
for b in BITS:
    p_w = predict(make_forward(w_bits=b))
    p_a = predict(make_forward(a_bits=b))
    p_wa = predict(make_forward(w_bits=b, a_bits=b))
    preds[b] = p_wa
    agree = (p_wa == pred_fp32).float().mean().item()
    results[label(b)] = {"pesi": acc(p_w), "attivazioni": acc(p_a), "entrambi": acc(p_wa), "accordo": agree}
    print(f"{label(b):10s} | {2 ** b:7d} | {acc(p_w):9.2%} | {acc(p_a):11.2%} | {acc(p_wa):11.2%} | {agree:.2%}")

# Memoria dei pesi: b bit per peso, bias sempre a 32 bit (accumulatore)
n_w = sum(l.weight.numel() for l in LAYERS)
n_b = sum(l.bias.numel() for l in LAYERS)
mem_kb = {b: (n_w * b + n_b * 32) / 8 / 1024 for b in [32] + BITS}

# ---- Figura 1: accuratezza e memoria
precs = [32] + BITS
names = [label(b) for b in precs]
x = np.arange(len(precs))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
cases = [("pesi", "solo pesi", PURPLE), ("attivazioni", "solo attivazioni", ORANGE),
         ("entrambi", "pesi + attivazioni", GREEN)]
wbar = 0.27
for k, (key, lab, col) in enumerate(cases):
    vals = [100 * results[n][key] for n in names]
    bars = a1.bar(x + (k - 1) * wbar, vals, wbar, color=col, label=lab)
    if key == "entrambi":
        a1.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=2, fontsize=10, fontweight="bold")
a1.axhline(100 * acc_fp32, color=BLUE, ls="--", lw=1.2)
a1.axhline(10, color=GREY, ls=":", lw=1.2)
a1.text(-0.45, 12, "a caso (10%)", color=GREY, fontsize=10, ha="left")
a1.set_xticks(x, [f"{n}\n{'' if b == 32 else f'{2 ** b} livelli'}" for n, b in zip(names, precs)])
a1.set_ylabel("accuratezza sul test (%)")
a1.set_ylim(0, 112)
a1.legend(loc="upper right", ncol=3, fontsize=10)
a1.set_title(f"Accuratezza al calare dei bit (FP32 = {acc_fp32:.2%})")

bars = a2.bar(names, [mem_kb[b] for b in precs], color=[PREC_COLOR[b] for b in precs])
a2.bar_label(bars, labels=[f"{mem_kb[b]:.1f}" for b in precs], padding=2, fontsize=10)
a2.set_ylabel("KB")
a2.set_ylim(0, mem_kb[32] * 1.18)
a2.set_title("Memoria dei pesi")
a2.tick_params(axis="x", rotation=30)
save(fig, "bit_1_accuratezza.png")


# %% ======================================================= 2. I PESI SUI LIVELLI
print("\n=== COME SI QUANTIZZANO I PESI ===")
w_fc = LAYERS[2].weight.detach()
w_filter = LAYERS[0].weight.detach()[0:1]               # filtro 0 di conv1, 1x1x3x3
fig, axs = plt.subplots(2, len(BITS_ZOOM), figsize=(4 * len(BITS_ZOOM), 7.5),
                        gridspec_kw={"height_ratios": [1.4, 1]})
for j, b in enumerate(BITS_ZOOM):
    # riga 1: pesi di una riga dello strato finale (la cifra "0") e i livelli disponibili
    a = axs[0, j]
    row = w_fc[0]
    s = row.abs().max().item() / (2 ** (b - 1) - 1)
    q = fake_quant(row, (s, 0, -(2 ** (b - 1) - 1), 2 ** (b - 1) - 1))
    a.hist(row.numpy(), bins=80, color=GREY, alpha=0.5, label="float32")
    a.hist(q.numpy(), bins=80, color=PREC_COLOR[b], alpha=0.85, label=f"INT{b}")
    if b <= 6:
        for k in range(-(2 ** (b - 1) - 1), 2 ** (b - 1)):
            a.axvline(k * s, color=PREC_COLOR[b], lw=0.6, alpha=0.5)
    err = (row - q).abs().mean() / row.abs().mean()
    a.set_title(f"INT{b}: {2 ** b - 1 if b > 1 else 3} valori possibili\nerrore medio {err:.1%}",
                color=PREC_COLOR[b])
    a.set_xlabel("valore del peso")
    if j == 0:
        a.set_ylabel("quanti pesi")
        a.legend(fontsize=9, loc="upper left")
    print(f"  INT{b}: pesi della cifra 0 -> {q.unique().numel()} valori distinti, errore medio {err:.1%}")
    # riga 2: un filtro 3x3
    ax = axs[1, j]
    wq = fake_quant(w_filter, weight_params(w_filter, b))[0, 0]
    ax.imshow(wq, cmap="coolwarm", vmin=-w_filter.abs().max(), vmax=w_filter.abs().max())
    for r in range(3):
        for c in range(3):
            ax.text(c, r, f"{wq[r, c]:+.2f}", ha="center", va="center", fontsize=11)
    ax.set_title(f"filtro 0 di conv1 a {b} bit", fontsize=11)
    ax.axis("off")
fig.suptitle("Pesi quantizzati: ogni peso viene spostato sul livello più vicino "
             "(a 2 bit restano solo -max, 0, +max)", fontsize=13)
save(fig, "bit_2_pesi.png")


# %% ======================================================= 3. FUNZIONI DI ATTIVAZIONE QUANTIZZATE
# Su un chip un'attivazione riceve un intero e restituisce un intero:
#   - ReLU: basta un clamp sugli interi (nessun calcolo)
#   - SiLU / sigmoide / tanh: si usa una tabella (LUT) con 2^b righe, calcolata una volta sola
# Qui l'ingresso x è quantizzato con b bit sull'intervallo [-6, 6] e l'uscita con b bit
# sull'intervallo della funzione: il risultato è una SCALA a gradini.
print("\n=== FUNZIONI DI ATTIVAZIONE QUANTIZZATE ===")
X_LO, X_HI = -6.0, 6.0
FUNCS = {
    "ReLU": (F.relu, (0.0, 6.0)),
    "SiLU": (F.silu, (-0.28, 6.0)),
    "sigmoide": (torch.sigmoid, (0.0, 1.0)),
    "tanh": (torch.tanh, (-1.0, 1.0)),
}
xs = torch.linspace(X_LO, X_HI, 3000)
fig, axs = plt.subplots(len(FUNCS), len(BITS_ZOOM), figsize=(4 * len(BITS_ZOOM), 3 * len(FUNCS)),
                        sharex=True)
for i, (fname, (f, (y_lo, y_hi))) in enumerate(FUNCS.items()):
    y_true = f(xs)
    for j, b in enumerate(BITS_ZOOM):
        a = axs[i, j]
        p_in = act_params(X_LO, X_HI, b)
        p_out = act_params(y_lo, y_hi, b)
        y_q = fake_quant(f(fake_quant(xs, p_in)), p_out)
        err = (y_q - y_true).abs().max().item()
        a.plot(xs, y_true, color=GREY, ls="--", lw=1.5, label="float32")
        a.plot(xs, y_q, color=PREC_COLOR[b], lw=2, drawstyle="steps-post", label=f"INT{b}")
        n_lev = y_q.unique().numel()
        a.set_title(f"{fname} INT{b}: {n_lev} valori, err. max {err:.2f}", fontsize=11,
                    color=PREC_COLOR[b])
        if j == 0:
            a.set_ylabel(fname)
        if i == len(FUNCS) - 1:
            a.set_xlabel("ingresso x")
        if i == 0 and j == 0:
            a.legend(fontsize=9, loc="upper left")
        print(f"  {fname:8s} INT{b}: {n_lev:3d} valori di uscita, errore massimo {err:.3f}")
fig.suptitle("Funzioni di attivazione quantizzate: ingresso e uscita su 2^b livelli -> una scala "
             "a gradini\n(ReLU = un clamp sugli interi; SiLU, sigmoide e tanh = una tabella di 2^b valori)",
             fontsize=13)
save(fig, "bit_3_funzioni_attivazione.png")


# %% ======================================================= 4. LA RELU VERA DELLA RETE
# Nella rete la ReLU di conv1 riceve l'accumulatore (preciso) e la sua uscita viene quantizzata
# con la scala calibrata. Con zero_point = 0 la ReLU diventa semplicemente clamp(q, 0, 2^b - 1):
# tutti i negativi finiscono nell'intero 0, i positivi sui 2^b - 1 gradini sopra.
print("\n=== LA RELU DI CONV1 ===")
pre = collect(test_x[:200])["pre_relu1"].flatten()
lo_pre, hi_pre = np.percentile(pre.numpy(), [0.1, 99.99])
xr = torch.linspace(float(lo_pre), float(RANGES["relu1"][1]) * 1.15, 3000)
fig, axs = plt.subplots(1, len(BITS_ZOOM), figsize=(4.2 * len(BITS_ZOOM), 4.6), sharey=True)
for a, b in zip(axs, BITS_ZOOM):
    p = act_params(*RANGES["relu1"], b)
    yq = fake_quant(F.relu(xr), p)
    # distribuzione dei valori veri che entrano nella ReLU (sullo sfondo)
    a2 = a.twinx()
    a2.hist(pre.numpy(), bins=150, range=(xr[0].item(), xr[-1].item()), color=BLUE, alpha=0.18, log=True)
    a2.set_yticks([]); a2.grid(False); a2.spines["right"].set_visible(False)
    a.plot(xr, F.relu(xr), color=GREY, ls="--", lw=1.5, label="ReLU float32")
    a.plot(xr, yq, color=PREC_COLOR[b], lw=2, drawstyle="steps-post", label=f"ReLU INT{b}")
    a.axvline(RANGES["relu1"][1], color=RED, ls=":", lw=1.2)
    a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
    used = quantize(F.relu(pre), *p).unique().numel()
    a.set_title(f"INT{b}: scala {p[0]:.4f}\n{used} livelli usati su {2 ** b}", color=PREC_COLOR[b])
    a.set_xlabel("uscita di conv1 (prima della ReLU)")
    print(f"  INT{b}: scala {p[0]:.5f}, livelli usati {used} su {2 ** b}")
axs[0].set_ylabel("uscita della ReLU")
axs[0].legend(loc="upper left", fontsize=9)
axs[-1].text(RANGES["relu1"][1], 0.02, " max calibrato", color=RED, fontsize=9,
             transform=axs[-1].get_xaxis_transform())
fig.suptitle("La ReLU di conv1 quantizzata (in azzurro: distribuzione dei valori veri che la "
             "attraversano)\noltre il massimo calibrato l'uscita satura", fontsize=13)
save(fig, "bit_4_relu_rete.png")


# %% ======================================================= 5. FEATURE MAP A OGNI PRECISIONE
fmap = collect(test_x[:1])["relu1"][0]
filters = [0, 3, 5]
fig, axs = plt.subplots(len(filters) + 1, len(precs), figsize=(2.2 * len(precs), 2.3 * (len(filters) + 1)))
for j, b in enumerate(precs):
    xin = test_x[0] if b == 32 else fake_quant(test_x[0], act_params(*RANGES["input"], b))
    axs[0, j].imshow(xin[0], cmap="gray_r")
    axs[0, j].set_title(label(b), color=PREC_COLOR[b], fontsize=14, fontweight="bold")
    for i, k in enumerate(filters):
        f_q = fmap[k] if b == 32 else fake_quant(fmap[k], act_params(*RANGES["relu1"], b))
        axs[i + 1, j].imshow(f_q, cmap="magma", vmin=0, vmax=fmap[k].max().item())
for i, a in enumerate(axs[:, 0]):
    a.set_ylabel("input" if i == 0 else f"conv1 filtro {filters[i - 1]}", fontsize=11)
for a in axs.flat:
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
fig.suptitle("Ingresso e uscite del primo strato a ogni precisione: sotto i 4 bit i dettagli spariscono")
save(fig, "bit_5_feature_map.png")


# %% ======================================================= 6. PER CIFRA ED ESEMPI
per_class = np.array([[(preds[b][test_y == c] == c).float().mean().item() * 100 for b in precs]
                      for c in range(10)])
fig = plt.figure(figsize=(15, 6.2))
gs = fig.add_gridspec(2, 7, width_ratios=[2.6, 0.25, 1, 1, 1, 1, 1])
a = fig.add_subplot(gs[:, 0])
im = a.imshow(per_class, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
for c in range(10):
    for j in range(len(precs)):
        v = per_class[c, j]
        a.text(j, c, f"{v:.0f}" if v < 99.95 else "100", ha="center", va="center", fontsize=10,
               color="white" if v < 30 else "black")
a.set_xticks(range(len(precs)), names)
a.set_yticks(range(10), [f"cifra {c}" for c in range(10)])
a.grid(False)
a.set_title("accuratezza per cifra (%)\npesi + attivazioni quantizzati")
fig.colorbar(im, ax=a, fraction=0.04, pad=0.02)

# immagini giuste in INT8 ma sbagliate con meno bit: come cambia la risposta
ok8 = preds[8] == test_y
cand = (ok8 & (preds[4] != test_y)).nonzero().flatten()
if len(cand) < 10:
    cand = torch.cat([cand, (ok8 & (preds[2] != test_y)).nonzero().flatten()])
for k, i in enumerate(cand[:10].tolist()):
    ax = fig.add_subplot(gs[k // 5, 2 + k % 5])
    ax.imshow(test_x[i, 0], cmap="gray_r")
    txt = "\n".join(f"{label(b)}: {preds[b][i].item()}" for b in [8, 6, 4, 2])
    ax.set_xlabel(txt, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title(f"vera: {test_y[i].item()}", fontsize=10)
fig.text(0.62, 0.97, "immagini giuste in INT8 che si perdono scendendo di bit", ha="center", fontsize=12)
save(fig, "bit_6_predizioni.png")


# %% ======================================================= SALVATAGGIO
out = {"bit": ["FP32"] + [label(b) for b in BITS], "accuratezza": results,
       "memoria_pesi_kb": {label(b): mem_kb[b] for b in precs},
       "accuratezza_per_cifra": {label(b): per_class[:, j].tolist() for j, b in enumerate(precs)}}
json.dump(out, open(HERE / "quantizzazione_bit.json", "w"), indent=1)
print("\nrisultati salvati in quantizzazione_bit.json")
