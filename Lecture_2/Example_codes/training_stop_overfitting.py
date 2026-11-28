"""
FERMARE L'OVERFITTING
=====================
Stessa rete di training_overfitting.py, con le contromisure.

  1. Stesse 500 immagini, con regolarizzazione:
       - data augmentation : rotazioni e spostamenti casuali, diversi a ogni epoca
       - dropout           : spegne a caso il 30% delle feature durante il training
       - weight decay      : penalizza i pesi grandi
       - early stopping    : ci fermiamo quando la validation smette di migliorare
                             e teniamo i pesi dell'epoca migliore
  2. Il rimedio più efficace: PIÙ DATI. Training su tutte le 55 000 immagini.
     Il modello finale viene salvato in tinycnn.pt (servirà per la quantizzazione)
     e le curve di entrambi i training in early_stopping.json.

Uso:  python training_stop_overfitting.py
"""

# %% ======================================================= IMPOSTAZIONI
import copy
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

HERE = Path(__file__).parent
SEED = 0
LR = 1e-3
N_SMALL = 500

# Regolarizzazione
P_DROPOUT = 0.3
WEIGHT_DECAY = 1e-3
PATIENCE_SMALL = 30      # early stopping: epoche senza miglioramento prima di fermarsi
PATIENCE_FULL = 3

torch.manual_seed(SEED)


# %% ======================================================= DATI
normalize = [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]

# Data augmentation: ogni volta che un'immagine viene letta è ruotata (±10°)
# e spostata (±10%) in modo diverso. Solo per il TRAIN: validation e test restano intatti.
augment = [transforms.RandomAffine(degrees=10, translate=(0.1, 0.1))]

train_plain = datasets.MNIST(HERE / "data", train=True, download=True,
                             transform=transforms.Compose(normalize))
train_aug = datasets.MNIST(HERE / "data", train=True, download=True,
                           transform=transforms.Compose(augment + normalize))
test_set = datasets.MNIST(HERE / "data", train=False, download=True,
                          transform=transforms.Compose(normalize))

# Stesso split dell'altro script (stesso seed)
perm = torch.randperm(60_000, generator=torch.Generator().manual_seed(SEED))
train_idx, val_idx = perm[:55_000], perm[55_000:]

val_loader = DataLoader(Subset(train_plain, val_idx), batch_size=1000)
test_loader = DataLoader(test_set, batch_size=1000)


# %% ======================================================= MODELLO
class TinyCNN(nn.Module):
    def __init__(self, p_dropout=0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # -> 8x14x14
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # -> 16x7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p_dropout),       # attivo solo in model.train(), spento in model.eval()
            nn.Linear(16 * 7 * 7, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# %% ======================================================= TRAINING CON EARLY STOPPING
criterion = nn.CrossEntropyLoss()


def train_one_epoch(model, loader, optimizer):
    model.train()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        tot_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    tot_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        logits = model(x)
        tot_loss += criterion(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot_loss / n, correct / n


def fit(model, train_loader, max_epochs, weight_decay, patience, print_every):
    # weight_decay in Adam: a ogni passo spinge i pesi un po' verso zero
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    history = []
    best_val_loss, best_epoch, best_weights = float("inf"), 0, None
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer)
        va_loss, va_acc = evaluate(model, val_loader)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))

        # Ci ricordiamo i pesi dell'epoca con la validation loss più bassa
        if va_loss < best_val_loss:
            best_val_loss, best_epoch = va_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())

        if epoch == 1 or epoch % print_every == 0:
            print(f"epoca {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:7.2%} "
                  f"| val loss {va_loss:.4f} acc {va_acc:7.2%} | {time.time() - t0:5.1f}s")

        # Early stopping
        if epoch - best_epoch >= patience:
            print(f"EARLY STOPPING all'epoca {epoch}: nessun miglioramento da {patience} epoche")
            break

    model.load_state_dict(best_weights)     # torniamo ai pesi migliori
    print(f"pesi ripristinati all'epoca {best_epoch} (val loss {best_val_loss:.4f})")
    return history, best_epoch


FIG = HERE / "figure"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, RED, GREEN = "#2563EB", "#EA580C", "#DC2626", "#16A34A"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"  -> figura salvata: figure/{name}")


def plot(history, best_epoch, title, filename):
    ep = [h["epoch"] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    a1.plot(ep, [h["train_loss"] for h in history], color=BLUE, lw=2.2, label="train")
    a1.plot(ep, [h["val_loss"] for h in history], "--", color=ORANGE, lw=2.2, label="validation")
    a2.plot(ep, [100 * h["train_acc"] for h in history], color=BLUE, lw=2.2, label="train")
    a2.plot(ep, [100 * h["val_acc"] for h in history], "--", color=ORANGE, lw=2.2, label="validation")
    for a, t in ((a1, "Loss"), (a2, "Accuratezza (%)")):
        a.axvline(best_epoch, color="k", ls=":", lw=1, label=f"migliore (epoca {best_epoch})")
        a.set_title(t); a.set_xlabel("epoca")
    a1.legend()
    fig.suptitle(title)
    save(fig, filename)


# %% ======================================================= 1. 500 IMMAGINI + REGOLARIZZAZIONE
print(f"\n=== 1. {N_SMALL} IMMAGINI CON REGOLARIZZAZIONE ===")
torch.manual_seed(SEED)
model = TinyCNN(p_dropout=P_DROPOUT)
small_loader = DataLoader(Subset(train_aug, train_idx[:N_SMALL]), batch_size=50, shuffle=True,
                          generator=torch.Generator().manual_seed(SEED))
hist_small, best_small = fit(model, small_loader, max_epochs=150, weight_decay=WEIGHT_DECAY,
                          patience=PATIENCE_SMALL, print_every=10)
_, test_acc_reg = evaluate(model, test_loader)
plot(hist_small, best_small, f"{N_SMALL} immagini, con regolarizzazione", "training_4_regolarizzazione.png")

prev = HERE / "overfitting.json"
if prev.exists():
    plain = json.load(open(prev))
    print(f"\ntest acc con {N_SMALL} immagini:")
    print(f"  senza regolarizzazione (training_overfitting.py): {plain['test_acc']:.2%}")
    print(f"  con regolarizzazione:                             {test_acc_reg:.2%}")
    # Confronto diretto delle due validation loss
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot([h["epoch"] for h in plain["history"]], [h["val_loss"] for h in plain["history"]],
            "--", color=RED, lw=2.4, label=f"senza regolarizzazione (test {plain['test_acc']:.1%})")
    ax.plot([h["epoch"] for h in hist_small], [h["val_loss"] for h in hist_small],
            color=GREEN, lw=2.4, label=f"con regolarizzazione (test {test_acc_reg:.1%})")
    ax.set_ylim(0, 1.0); ax.set_xlabel("epoca"); ax.set_ylabel("loss di validation")
    ax.set_title(f"{N_SMALL} immagini di train: la regolarizzazione impedisce alla validation di risalire")
    ax.legend()
    save(fig, "training_4b_confronto.png")
else:
    print(f"\ntest acc con regolarizzazione: {test_acc_reg:.2%}")


# %% ======================================================= 2. TUTTI I DATI
print("\n=== 2. TUTTE LE 55 000 IMMAGINI ===")
torch.manual_seed(SEED)
model = TinyCNN()
full_loader = DataLoader(Subset(train_plain, train_idx), batch_size=64, shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
history, best_epoch = fit(model, full_loader, max_epochs=15, weight_decay=0.0,
                          patience=PATIENCE_FULL, print_every=1)

test_loss, test_acc = evaluate(model, test_loader)
print(f"\nTEST SET (mai usato finora): loss {test_loss:.4f}, accuratezza {test_acc:.2%}")
plot(history, best_epoch, "55 000 immagini di train", "training_5_completo.png")

torch.save(model.state_dict(), HERE / "tinycnn.pt")
# Curve dei due training: servono per rifare i grafici delle slide
json.dump({"regolarizzazione_500": {"history": hist_small, "best_epoch": best_small, "test_acc": test_acc_reg},
           "completo_55000": {"history": history, "best_epoch": best_epoch, "test_acc": test_acc}},
          open(HERE / "early_stopping.json", "w"), indent=1)
print(f"modello salvato in {HERE / 'tinycnn.pt'}")
