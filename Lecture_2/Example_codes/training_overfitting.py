"""
TRAINING E OVERFITTING
======================
Alleniamo una piccola CNN a riconoscere le cifre scritte a mano (MNIST).

  1. Dati           : caricamento, normalizzazione, split train / validation / test
  2. Modello        : una CNN da ~9 000 parametri
  3. Controlli      : loss iniziale e "imparare a memoria" un minibatch
  4. Learning rate  : confronto di 4 valori
  5. Overfitting    : 500 immagini, nessuna regolarizzazione

Uso:  python training_overfitting.py
(In VS Code le celle "# %%" si possono eseguire una alla volta.)
"""

# %% ======================================================= IMPOSTAZIONI
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # salva i grafici su file, senza aprire finestre
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

HERE = Path(__file__).parent
SEED = 0              # fissare il seed = stessi risultati a ogni esecuzione
BATCH_SIZE = 64       # immagini per passo di ottimizzazione
LR = 1e-3             # learning rate di Adam
N_SMALL = 500         # immagini di train per l'esperimento di overfitting
EPOCHS_SMALL = 150

torch.manual_seed(SEED)

FIG = HERE / "figure"              # tutti i grafici finiscono qui
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, RED, GREEN, GREY = "#2563EB", "#EA580C", "#DC2626", "#16A34A", "#6B7280"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"  -> figura salvata: figure/{name}")


# %% ======================================================= 1. DATI
print("\n=== 1. DATI ===")

# Ogni immagine MNIST è 28x28 pixel in scala di grigi, valori 0..255.
# ToTensor   -> tensore 1x28x28 con valori 0..1
# Normalize  -> sottrae la media (0,1307) e divide per la deviazione standard (0,3081)
#               dei pixel di MNIST: input centrati in 0 rendono l'ottimizzazione più stabile.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_set = datasets.MNIST(HERE / "data", train=True, download=True, transform=transform)  # 60 000
test_set = datasets.MNIST(HERE / "data", train=False, download=True, transform=transform)  # 10 000

# Dalle 60 000 immagini di train ne mettiamo da parte 5 000 per la VALIDATION:
#   train      -> per aggiornare i pesi
#   validation -> per prendere decisioni (learning rate, quando fermarsi, ...)
#   test       -> solo alla fine, per misurare il risultato in modo onesto
perm = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(SEED))
train_idx, val_idx = perm[:55_000], perm[55_000:]

val_loader = DataLoader(Subset(train_set, val_idx), batch_size=1000)
test_loader = DataLoader(test_set, batch_size=1000)

x, y = train_set[0]
print(f"train {len(train_idx)} | validation {len(val_idx)} | test {len(test_set)}")
print(f"un'immagine: shape {tuple(x.shape)}, etichetta {y}, "
      f"pixel da {x.min():.2f} a {x.max():.2f}")

# Figura: 3 esempi per ogni cifra (pixel originali 0..255)
fig, axs = plt.subplots(3, 10, figsize=(10, 3.4))
for c in range(10):
    examples = (train_set.targets == c).nonzero().flatten()[:3]
    for r, i in enumerate(examples.tolist()):
        axs[r, c].imshow(train_set.data[i], cmap="gray_r")
        axs[r, c].axis("off")
    axs[0, c].set_title(str(c), fontsize=14)
fig.suptitle("MNIST: cifre scritte a mano, 28 x 28 pixel in scala di grigi")
save(fig, "dataset_esempi.png")


# %% ======================================================= 2. MODELLO
print("\n=== 2. MODELLO ===")

class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Estrazione di feature: ogni blocco = convoluzione + ReLU + max pooling
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),   # 1x28x28  -> 8x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 8x28x28  -> 8x14x14
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # 8x14x14  -> 16x14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                             # 16x14x14 -> 16x7x7
        )
        # Classificazione: 16*7*7 = 784 numeri -> 10 punteggi (logits), uno per cifra
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = TinyCNN()
print(model)
for name, p in model.named_parameters():
    print(f"  {name:22s} {str(tuple(p.shape)):16s} {p.numel():6d}")
n_params = sum(p.numel() for p in model.parameters())
print(f"totale {n_params} parametri = {n_params * 4 / 1024:.1f} KB in float32")


# %% ======================================================= FUNZIONI DI TRAINING
criterion = nn.CrossEntropyLoss()   # loss per classificazione: softmax + log-verosimiglianza


def train_one_epoch(model, loader, optimizer):
    """Un passaggio su tutti i dati di train. Restituisce (loss, accuratezza)."""
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad()          # 1. azzera i gradienti del passo precedente
        logits = model(x)              # 2. forward
        loss = criterion(logits, y)    # 3. calcola l'errore
        loss.backward()                # 4. backward: gradiente della loss rispetto a ogni peso
        optimizer.step()               # 5. aggiorna i pesi
        tot_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


@torch.no_grad()                       # in valutazione non servono gradienti
def evaluate(model, loader):
    """Loss e accuratezza su un dataset, senza modificare i pesi."""
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        tot_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


# %% ======================================================= 3. CONTROLLI
print("\n=== 3. CONTROLLI PRIMA DI ALLENARE ===")

# 3a. Con pesi casuali la rete tira a indovinare fra 10 classi:
#     la loss iniziale deve essere circa -ln(1/10) = ln(10) = 2,30.
xb, yb = next(iter(DataLoader(Subset(train_set, train_idx), batch_size=256, shuffle=True)))
with torch.no_grad():
    print(f"loss iniziale {criterion(model(xb), yb).item():.3f}  (atteso {math.log(10):.3f})")

# 3b. Se la rete non riesce a imparare a memoria 64 immagini, c'è un bug.
torch.manual_seed(SEED)
m = TinyCNN()
opt = torch.optim.Adam(m.parameters(), lr=LR)
xb, yb = xb[:64], yb[:64]
steps, mb_loss, mb_acc = [], [], []
for step in range(1, 201):
    m.train()
    opt.zero_grad()
    loss = criterion(m(xb), yb)
    loss.backward()
    opt.step()
    acc = (m(xb).argmax(1) == yb).float().mean().item()
    steps.append(step); mb_loss.append(loss.item()); mb_acc.append(acc)
    if step in (1, 25, 50, 100, 200):
        print(f"  un minibatch, passo {step:3d}: loss {loss.item():.4f}  accuratezza {acc:.0%}")

first_100 = next(s for s, a in zip(steps, mb_acc) if a == 1.0)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
a1.plot(steps, mb_loss, color=BLUE, lw=2.2)
a1.axhline(math.log(10), color=GREY, ls="--", lw=1)
a1.text(200, math.log(10) * 0.6, "ln(10) = 2,30: tirare a indovinare", ha="right", color=GREY)
a1.set_yscale("log"); a1.set_title("loss (scala log)"); a1.set_xlabel("passo")
a2.plot(steps, [100 * a for a in mb_acc], color=GREEN, lw=2.2)
a2.axvline(first_100, color=GREY, ls=":", lw=1)
a2.text(first_100 + 4, 50, f"100% al passo {first_100}", color=GREY)
a2.set_title("accuratezza sulle 64 immagini (%)"); a2.set_xlabel("passo")
fig.suptitle("Controllo: la rete riesce a imparare a memoria un minibatch?")
save(fig, "training_1_controllo.png")


# %% ======================================================= 4. LEARNING RATE
print("\n=== 4. LEARNING RATE: 300 passi per ciascun valore ===")
# Stessa inizializzazione e stessi batch: cambia solo il learning rate.
lr_curves = {}
for lr in [1e-1, 1e-2, 1e-3, 1e-4]:
    torch.manual_seed(SEED)
    m = TinyCNN()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    loader = DataLoader(Subset(train_set, train_idx), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    losses = []
    m.train()
    for step, (xb, yb) in enumerate(loader):
        if step == 300:
            break
        opt.zero_grad()
        loss = criterion(m(xb), yb)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    lr_curves[lr] = losses
    print(f"  lr {lr:<7g} loss media degli ultimi 50 passi: {sum(losses[-50:]) / 50:.3f}")

fig, ax = plt.subplots(figsize=(10, 4.2))
lr_colors = {1e-1: RED, 1e-2: ORANGE, 1e-3: BLUE, 1e-4: GREY}
for lr, losses in lr_curves.items():
    t = torch.tensor(losses)
    smooth = t.unfold(0, 20, 1).mean(1)              # media mobile su 20 passi
    ax.plot(range(20, len(losses) + 1), smooth, color=lr_colors[lr], lw=2.4,
            label=f"lr = {lr:g}" + ("  (scelto)" if lr == LR else ""))
ax.set_xlabel("passo"); ax.set_ylabel("loss di train (media mobile)")
ax.set_ylim(0, 2.5); ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
ax.set_title("Learning rate: troppo alto non impara, troppo basso è lento")
save(fig, "training_2_learning_rate.png")
print("  troppo alto non impara, troppo basso è lento.")
print(f"  1e-2 è il più veloce all'inizio ma vicino all'instabilità: scegliamo lr = {LR:g}, più sicuro.")


# %% ======================================================= 5. OVERFITTING
print(f"\n=== 5. {N_SMALL} IMMAGINI, NESSUNA REGOLARIZZAZIONE ===")
# Poche immagini e tante epoche: la rete impara a memoria il train
# e smette di migliorare (anzi peggiora) su immagini nuove.
torch.manual_seed(SEED)
model = TinyCNN()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
small_loader = DataLoader(Subset(train_set, train_idx[:N_SMALL]), batch_size=50, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))

history = []
best_val_loss, best_epoch = float("inf"), 0
t0 = time.time()
for epoch in range(1, EPOCHS_SMALL + 1):
    tr_loss, tr_acc = train_one_epoch(model, small_loader, optimizer)
    va_loss, va_acc = evaluate(model, val_loader)
    history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                        val_loss=va_loss, val_acc=va_acc))
    if va_loss < best_val_loss:
        best_val_loss, best_epoch = va_loss, epoch
    if epoch == 1 or epoch % 10 == 0:
        print(f"epoca {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:7.2%} "
              f"| val loss {va_loss:.4f} acc {va_acc:7.2%} | {time.time() - t0:5.1f}s")

test_loss, test_acc = evaluate(model, test_loader)
print(f"\nvalidation loss minima all'epoca {best_epoch} ({best_val_loss:.4f}), "
      f"all'ultima epoca {history[-1]['val_loss']:.4f}")
print(f"train acc {history[-1]['train_acc']:.2%}  vs  test acc {test_acc:.2%}  -> overfitting")


# %% ======================================================= GRAFICO
ep = [h["epoch"] for h in history]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
a1.plot(ep, [h["train_loss"] for h in history], color=BLUE, lw=2.2, label="train")
a1.plot(ep, [h["val_loss"] for h in history], "--", color=ORANGE, lw=2.2, label="validation")
a2.plot(ep, [100 * h["train_acc"] for h in history], color=BLUE, lw=2.2, label="train")
a2.plot(ep, [100 * h["val_acc"] for h in history], "--", color=ORANGE, lw=2.2, label="validation")
for a, title in ((a1, "Loss"), (a2, "Accuratezza (%)")):
    a.axvspan(best_epoch, ep[-1], color=RED, alpha=0.06)
    a.axvline(best_epoch, color="k", ls=":", lw=1, label=f"minimo validation (epoca {best_epoch})")
    a.set_title(title); a.set_xlabel("epoca")
a1.text(ep[-1] * 0.6, history[-1]["val_loss"] * 1.15, "overfitting", color=RED, fontsize=14)
a1.legend()
fig.suptitle(f"{N_SMALL} immagini di train, nessuna regolarizzazione")
save(fig, "training_3_overfitting.png")

# Salviamo la storia: training_stop_overfitting.py la usa per il confronto
json.dump({"history": history, "best_epoch": best_epoch, "test_acc": test_acc},
          open(HERE / "overfitting.json", "w"))
