"""
Addestramento CNN MNIST per STM32N6570-DK (NPU Neural-ART).

Output in ./models:
  mnist_cnn.h5               modello Keras float32
  mnist_cnn_float.tflite     TFLite float32 (riferimento)
  mnist_cnn_int8.tflite      TFLite quantizzato INT8 -> da dare a ST Edge AI Core / X-CUBE-AI
  model_summary.txt          layer, shape, parametri, accuracy
  training_curves.png        loss/accuracy
  test_samples.h             10 immagini di test (una per cifra) per validare il firmware

Convenzioni I/O del modello INT8 (importanti per il firmware):
  input : uint8 [1,28,28,1], pixel 0..255, sfondo NERO (0) e tratto BIANCO (255)
  output: float32 [1,10], probabilità softmax per le cifre 0..9
"""
import argparse
import os

import numpy as np
import tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
DATA_DIR = os.path.join(HERE, "data")

tf.random.set_seed(42)
np.random.seed(42)


def load_mnist():
    path = os.path.join(DATA_DIR, "mnist.npz")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data(path=path)
    x_train = x_train[..., np.newaxis]  # (N,28,28,1) uint8
    x_test = x_test[..., np.newaxis]
    return (x_train, y_train), (x_test, y_test)


def build_model():
    """CNN compatta: solo layer supportati dall'NPU Neural-ART (Conv, BN, ReLU, MaxPool, Dense)."""
    inp = tf.keras.Input(shape=(28, 28, 1), name="input")
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inp)

    x = tf.keras.layers.Conv2D(16, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)  # 14x14

    x = tf.keras.layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)  # 7x7

    x = tf.keras.layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.MaxPooling2D()(x)  # 3x3

    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    x = tf.keras.layers.Dense(10, activation="softmax", name="output")(x)
    return tf.keras.Model(inp, x, name="mnist_cnn_stm32")


def make_datasets(x_train, y_train, x_val, y_val, batch):
    # Augmentation SOLO nel dataset (non nel modello esportato): simula cifre disegnate
    # a mano sul touch, che sono meno centrate/dritte di quelle MNIST.
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.08, fill_mode="constant"),
        tf.keras.layers.RandomTranslation(0.12, 0.12, fill_mode="constant"),
        tf.keras.layers.RandomZoom((-0.15, 0.15), fill_mode="constant"),
    ])

    def aug(x, y):
        x = tf.cast(x, tf.float32)
        x = augment(x, training=True)
        return tf.clip_by_value(x, 0.0, 255.0), y

    ds_train = (tf.data.Dataset.from_tensor_slices((x_train, y_train))
                .shuffle(10000, seed=42)
                .batch(batch)
                .map(aug, num_parallel_calls=tf.data.AUTOTUNE)
                .prefetch(tf.data.AUTOTUNE))
    ds_val = (tf.data.Dataset.from_tensor_slices((x_val.astype(np.float32), y_val))
              .batch(batch).prefetch(tf.data.AUTOTUNE))
    return ds_train, ds_val


def convert_float(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    return conv.convert()


def convert_int8(model, x_calib):
    def representative_dataset():
        for i in range(0, len(x_calib)):
            yield [x_calib[i:i + 1].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative_dataset
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.uint8     # pixel grezzi 0..255 dal framebuffer
    conv.inference_output_type = tf.float32  # probabilità direttamente leggibili
    return conv.convert()


def eval_tflite(tflite_bytes, x, y):
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    correct = 0
    for i in range(len(x)):
        interp.set_tensor(inp["index"], x[i:i + 1].astype(inp["dtype"]))
        interp.invoke()
        correct += int(np.argmax(interp.get_tensor(out["index"])[0]) == y[i])
    return correct / len(x), inp, out


def write_test_header(x_test, y_test, path):
    idx = [int(np.where(y_test == d)[0][0]) for d in range(10)]
    with open(path, "w") as f:
        f.write("/* 10 immagini MNIST di test (cifre 0..9), uint8 28x28, generate da train.py */\n")
        f.write("#ifndef TEST_SAMPLES_H\n#define TEST_SAMPLES_H\n\n#include <stdint.h>\n\n")
        f.write("static const uint8_t test_labels[10] = {%s};\n\n" % ", ".join(str(d) for d in range(10)))
        f.write("static const uint8_t test_images[10][28 * 28] = {\n")
        for i in idx:
            px = x_test[i].flatten()
            f.write("  {" + ", ".join(str(int(v)) for v in px) + "},\n")
        f.write("};\n\n#endif /* TEST_SAMPLES_H */\n")


def plot_history(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, a in (("loss", ax[0]), ("accuracy", ax[1])):
        a.plot(hist.history[k], label="train")
        a.plot(hist.history["val_" + k], label="val")
        a.set_title(k); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_tr, y_tr = x_train[:-5000], y_train[:-5000]
    print(f"train {x_tr.shape}  val {x_val.shape}  test {x_test.shape}")

    model = build_model()
    model.summary()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    ds_train, ds_val = make_datasets(x_tr, y_tr, x_val, y_val, args.batch)
    hist = model.fit(
        ds_train, validation_data=ds_val, epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        ],
    )

    _, keras_acc = model.evaluate(x_test.astype(np.float32), y_test, verbose=0)
    print(f"\nKeras float32 test accuracy: {keras_acc:.4f}")

    model.save(os.path.join(MODELS_DIR, "mnist_cnn.h5"))

    tfl_float = convert_float(model)
    with open(os.path.join(MODELS_DIR, "mnist_cnn_float.tflite"), "wb") as f:
        f.write(tfl_float)

    # Calibrazione quantizzazione: 1000 immagini di training
    calib = x_tr[np.random.choice(len(x_tr), 1000, replace=False)]
    tfl_int8 = convert_int8(model, calib)
    with open(os.path.join(MODELS_DIR, "mnist_cnn_int8.tflite"), "wb") as f:
        f.write(tfl_int8)

    int8_acc, inp, out = eval_tflite(tfl_int8, x_test, y_test)
    print(f"TFLite INT8 test accuracy:   {int8_acc:.4f}")

    plot_history(hist, os.path.join(MODELS_DIR, "training_curves.png"))
    write_test_header(x_test, y_test, os.path.join(MODELS_DIR, "test_samples.h"))

    lines = []
    model.summary(print_fn=lambda s: lines.append(s))
    q = inp["quantization"]
    with open(os.path.join(MODELS_DIR, "model_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")
        f.write(f"Keras float32 test accuracy : {keras_acc:.4f}\n")
        f.write(f"TFLite INT8  test accuracy  : {int8_acc:.4f}\n")
        f.write(f"Dimensione .tflite float    : {len(tfl_float) / 1024:.1f} KB\n")
        f.write(f"Dimensione .tflite int8     : {len(tfl_int8) / 1024:.1f} KB\n\n")
        f.write(f"INT8 input : {inp['dtype'].__name__} {list(inp['shape'])}  scale={q[0]}  zero_point={q[1]}\n")
        f.write(f"INT8 output: {out['dtype'].__name__} {list(out['shape'])}\n")
    print("\nFile salvati in", MODELS_DIR)


if __name__ == "__main__":
    main()
