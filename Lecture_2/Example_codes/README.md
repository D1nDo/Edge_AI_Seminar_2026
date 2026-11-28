# Lecture 2 · Example code: TinyCNN on MNIST

Code for the live demos of Lecture 2 (*Training, quantization and deployment of neural networks
for Edge AI*). Every result shown on the slides of the training and quantization chapters comes
from these scripts, with a fixed seed (`SEED = 0`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CPU only, no GPU needed. On the first run MNIST is downloaded to `data/` (about 60 MB).

## Scripts

Run them from this folder, in this order:

| Script | What it does | Slides | Time* |
|---|---|---|---|
| `training_overfitting.py` | Data split, TinyCNN, sanity checks, learning-rate comparison, overfitting on 500 images for 150 epochs | 16–21, 24 | ~2 min |
| `training_stop_overfitting.py` | Same 500 images with augmentation, dropout, weight decay and early stopping; then full training on 55,000 images with early stopping. Saves `tinycnn.pt` | 22, 24 | ~4 min |
| `matrice_confusione.py` | Confusion matrix and misclassified test images of `tinycnn.pt` | 25 | ~10 s |
| `quantizzazione_bit.py` | Fake-quantization study from FP32 down to INT2: weights only, activations only, both | 29–41 | ~30 s |

\* On a laptop CPU.

`tinycnn.pt` is already included, so `matrice_confusione.py` and `quantizzazione_bit.py` can run
right away. `training_stop_overfitting.py` rewrites it, and with seed 0 the new file has the same
weights.

The scripts use `# %%` cells, so in VS Code you can also run them one cell at a time.

## Expected results

| Experiment | Result |
|---|---|
| 500 images, no regularization (150 epochs) | validation loss minimum 0.33 at epoch 21, 0.50 at epoch 150; train 100%, **test 92.3%** |
| 500 images, augmentation + dropout 0.3 + weight decay 0.001 | **test 96.6%** |
| 55,000 images, early stopping (patience 3, at most 15 epochs) | stops at epoch 12, keeps epoch 9 (val. loss 0.0461), **test 98.69%**, 131 errors |
| Most confused pairs (true → predicted) | 5 → 3 (7), 9 → 4 (7), 9 → 5 (7) |
| Quantization, weights + activations | FP32 98.69% · INT16 98.69% · INT8 98.69% · INT6 98.63% · INT4 97.14% · INT2 10.48% |
| Weight memory | FP32 35.5 KB · INT8 9.0 KB · INT4 4.6 KB · INT2 2.3 KB |

Results can differ in the last decimal on other PyTorch versions or hardware.

## Outputs

| File | Content |
|---|---|
| `figure/*.png` | All the plots (`training_*`, `bit_*`) |
| `overfitting.json` | Training curves of the run without regularization |
| `early_stopping.json` | Training curves of the two runs in `training_stop_overfitting.py` |
| `matrice_confusione.json` | Confusion matrix and most confused pairs |
| `quantizzazione_bit.json` | Accuracy for every precision and weight memory |

## The network

TinyCNN: Conv 3×3 (8) → ReLU → MaxPool → Conv 3×3 (16) → ReLU → MaxPool → Linear (784 → 10).
9,098 parameters, about 0.29 M MACs per image.

## Notes

- The quantization here is a **simulation** (fake quantization): values are rounded to b-bit
  integers and converted back to float, so all the math stays in float32 and the biases stay at
  32 bits. It measures the accuracy cost of each precision; it does not produce a file for a board.
  Lecture 1 shows a real deployment, on the STM32N6 NPU (`../../Lecture_1/mnist_stm32n6`).
- Comments and printed messages in the code are in Italian.
