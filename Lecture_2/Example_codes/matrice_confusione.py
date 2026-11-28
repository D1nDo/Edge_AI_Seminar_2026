"""
MATRICE DI CONFUSIONE: DOVE SBAGLIA LA RETE
===========================================
Valuta il modello float32 (tinycnn.pt) sulle 10 000 immagini di test e mostra:
  - la matrice di confusione (righe = classe vera, colonne = classe predetta)
  - le coppie di cifre confuse più spesso
  - alcuni esempi di immagini sbagliate

Figure in figure/training_6_*.png, numeri in matrice_confusione.json
Richiede tinycnn.pt (creato da training_stop_overfitting.py, o quello già incluso).
Uso:  python matrice_confusione.py
"""

# %% ======================================================= IMPOSTAZIONI
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

HERE = Path(__file__).parent
FIG = HERE / "figure"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 12})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"  -> figura salvata: figure/{name}")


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
test_set = datasets.MNIST(HERE / "data", train=False, download=True, transform=normalize)
test_x, test_y = next(iter(DataLoader(test_set, batch_size=len(test_set))))

with torch.no_grad():
    pred = model(test_x).argmax(1)


# %% ======================================================= 1. MATRICE DI CONFUSIONE
print("\n=== MATRICE DI CONFUSIONE ===")
cm = np.zeros((10, 10), dtype=int)
for t, p in zip(test_y.tolist(), pred.tolist()):
    cm[t, p] += 1
n_err = int(cm.sum() - np.trace(cm))
print(f"accuratezza {np.trace(cm) / cm.sum():.2%}  ->  {n_err} errori su {cm.sum()}")

off = cm.copy()
np.fill_diagonal(off, 0)
pairs = sorted(((off[t, p], t, p) for t in range(10) for p in range(10) if off[t, p] > 0), reverse=True)
print("coppie più confuse (vera -> predetta):")
for n, t, p in pairs[:5]:
    print(f"  {t} -> {p}: {n}")

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(np.where(cm > 0, cm, np.nan), cmap="Blues", norm=LogNorm(vmin=1, vmax=cm.max()))
for t in range(10):
    for p in range(10):
        if cm[t, p] > 0:
            ax.text(p, t, str(cm[t, p]), ha="center", va="center", fontsize=10,
                    color="white" if cm[t, p] > 100 else "black")
ax.set_xticks(range(10)); ax.set_yticks(range(10))
ax.set_xlabel("predetta"); ax.set_ylabel("vera")
ax.set_title(f"Matrice di confusione: {n_err} errori su {cm.sum()}")
fig.colorbar(im, ax=ax, label="immagini (scala log)")
save(fig, "training_6_confusione.png")


# %% ======================================================= 2. ESEMPI DI ERRORI
# Le 12 immagini sbagliate su cui la rete è più sicura della risposta (sbagliata)
with torch.no_grad():
    conf = torch.softmax(model(test_x), 1).max(1).values
wrong = (pred != test_y).nonzero().flatten()
wrong = wrong[conf[wrong].argsort(descending=True)][:12]
fig, axs = plt.subplots(2, 6, figsize=(12, 4.5))
for a, i in zip(axs.flat, wrong.tolist()):
    a.imshow(test_set.data[i], cmap="gray_r")
    a.set_title(f"{test_y[i].item()} → {pred[i].item()}", fontsize=14)
    a.axis("off")
fig.suptitle("Errori: vera → predetta")
save(fig, "training_6_errori.png")

json.dump({"errori": n_err, "matrice": cm.tolist(),
           "coppie": [{"vera": t, "predetta": p, "n": int(n)} for n, t, p in pairs],
           "esempi_errori": [{"indice": i, "vera": test_y[i].item(), "predetta": pred[i].item()}
                             for i in wrong.tolist()]},
          open(HERE / "matrice_confusione.json", "w"), indent=1)
print("\nrisultati salvati in matrice_confusione.json")
