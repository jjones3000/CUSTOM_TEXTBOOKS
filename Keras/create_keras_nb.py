#!/usr/bin/env python3
"""Build Keras/KERAS.ipynb — a tutorial notebook from official keras-io examples."""

from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parent / "KERAS.ipynb"


def md(source: str) -> dict:
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str) -> dict:
    return nbf.v4.new_code_cell(source.strip() + "\n")


CELLS = [
    md(
        """
# Keras tutorial

**This notebook is the keyboard. [KERAS.html](KERAS.html) is the notes.**

This notebook accompanies the KERAS.html text. KERAS.html explains the ideas. This file is where you run the code. Use the same section numbers in both files (0 through 8). Later cells reuse variables from earlier cells (`model`, `clf`, the MNIST images, `fn`). Run the sections in order.

| Step | Run here | Read first in [KERAS.html](KERAS.html) | Official source |
| --- | --- | --- | --- |
| 0 | Setup and backend | [Setup and backend](KERAS.html#setup-and-backend) | [Getting started](https://keras.io/getting_started/) |
| 1 | Sequential stack | [A Sequential stack](KERAS.html#a-sequential-stack) | [sequential_model.py](https://github.com/keras-team/keras-io/blob/master/guides/sequential_model.py) |
| 2 | Binary `compile` / `fit` | [Binary classification](KERAS.html#binary-classification-with-compile-fit-evaluate-predict) | [Training & evaluation](https://keras.io/guides/training_with_built_in_methods/) |
| 3 | MNIST convnet | [MNIST convnet](KERAS.html#mnist-convnet) | [mnist_convnet.py](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py) |
| 4 | Functional API | [Functional API](KERAS.html#functional-api) | [functional_api.py](https://github.com/keras-team/keras-io/blob/master/guides/functional_api.py) |
| 5 | Callbacks | [Callbacks](KERAS.html#callbacks-early-stopping-and-checkpoints) | [Writing callbacks](https://keras.io/guides/writing_your_own_callbacks/) |
| 6 | Overfitting on purpose | [Overfitting on purpose](KERAS.html#overfitting-on-purpose) | — |
| 7 | Imbalanced metrics | [Imbalanced metrics](KERAS.html#imbalanced-metrics) | — |
| 8 | Save and reload | [Save and reload](KERAS.html#save-and-reload) | [Serialization](https://keras.io/guides/serialization_and_saving/) |

Install once:

```bash
pip install --upgrade keras tensorflow matplotlib scikit-learn
```

Keras 3 needs a backend. TensorFlow 2.16+ installs Keras 3 by default. Configure the backend **before** importing Keras if you want JAX or PyTorch instead.
"""
    ),
    md(
        """
## 0. Setup and backend

Notes: [KERAS.html — Setup and backend](KERAS.html#setup-and-backend).
"""
    ),
    code(
        """
import os

# Must be set before importing keras. Options: "tensorflow", "jax", "torch".
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import numpy as np
import matplotlib.pyplot as plt

import keras
from keras import layers

print("keras", keras.__version__)
try:
    print("backend", keras.config.backend())
except Exception:
    print("backend", os.environ.get("KERAS_BACKEND", "unknown"))
np.random.seed(0)
keras.utils.set_random_seed(0)
"""
    ),
    md(
        """
## 1. A Sequential stack

A **Sequential** model is the simplest Keras model: a Python list of layers, run from first to last.

A **layer** is one step of math (multiply by weights, add a bias, maybe ReLU).

A **tensor** is a list or table of numbers (a NumPy array). Each Sequential layer takes one tensor in and gives one tensor out.

The code below builds `model` with four ticket numbers in, a hidden layer of 2 units, and one score out. Scores are random until section 2. Do not use Sequential for a skip, two inputs, or a shared layer — that is section 4.

Read first: [KERAS.html — A Sequential stack](KERAS.html#a-sequential-stack).
"""
    ),
    code(
        """
model = keras.Sequential(
    [
        keras.Input(shape=(4,)),
        layers.Dense(2, activation="relu", name="hidden"),
        layers.Dense(1, name="logit"),
    ],
    name="tiny_sequential",
)
model.summary()

# Practical example: one ticket as a length-4 input tensor.
# Columns: urgency (1–3), impact (1–3), word count, hours since opened.
ticket = np.array([[3, 2, 40, 6]], dtype="float32")
print("one ticket  input tensor  shape", ticket.shape, " values", ticket[0])
out = model.predict(ticket, verbose=0)
print("one ticket  output tensor shape", out.shape, " logit", float(out[0, 0]))

# A batch is the same stack, first axis = how many rows.
batch = np.array(
    [
        [3, 2, 40, 6],   # hot, wordy, open 6h
        [1, 1, 8, 1],    # quiet, short, just opened
    ],
    dtype="float32",
)
batch_out = model.predict(batch, verbose=0)
print("batch       input tensor  shape", batch.shape)
print("batch       output tensor shape", batch_out.shape, " logits", batch_out.ravel())
print("(untrained weights — these logits are random guesses, not predictions yet)")
"""
    ),
    md(
        """
Weights exist only after the input shape is known. For a `Dense` layer:

```text
parameters = (inputs × units) + units   # the last term is one bias per unit
```

That is the same formula as [counting trainable parameters](KERAS.md#counting-trainable-parameters) in the notes.
"""
    ),
    code(
        """
def dense_params(n_in, n_units):
    return n_in * n_units + n_units


print("hidden Dense(2) on 4 inputs:", dense_params(4, 2))
print("logit Dense(1) on 2 inputs: ", dense_params(2, 1))
print("trainable from summary:     ", model.count_params())
"""
    ),
    md(
        """
## 2. Binary classification with `compile` / `fit` / `evaluate` / `predict`

Notes: [KERAS.html — Binary classification](KERAS.html#binary-classification-with-compile-fit-evaluate-predict).

Same API as the Keras page in the notes: three numeric features (urgency, impact, word count) → hidden ReLU layer → sigmoid *P*(safety signal). Labels are 0/1. Loss is binary cross-entropy.

This is the built-in training loop from the [training & evaluation guide](https://keras.io/guides/training_with_built_in_methods/).
"""
    ),
    code(
        """
rng = np.random.default_rng(0)
n = 400
urgency = rng.integers(1, 4, size=n)
impact = rng.integers(1, 4, size=n)
n_words = rng.integers(5, 80, size=n)
X = np.column_stack([urgency, impact, n_words]).astype("float32")
# Stand-in rule: hotter + wordier tickets more often a signal.
logit = 0.9 * urgency + 0.7 * impact + 0.03 * n_words - 4.0
p = 1 / (1 + np.exp(-logit))
y = (rng.random(n) < p).astype("float32")

n_train = 320
X_train, X_test = X[:n_train], X[n_train:]
y_train, y_test = y[:n_train], y[n_train:]
print("train positives", int(y_train.sum()), "/", n_train)
"""
    ),
    code(
        """
clf = keras.Sequential(
    [
        layers.Input(shape=(3,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ]
)
clf.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
clf.summary()

history = clf.fit(
    X_train,
    y_train,
    epochs=25,
    batch_size=16,
    validation_split=0.2,
    verbose=0,
)
test_loss, test_acc = clf.evaluate(X_test, y_test, verbose=0)
print("test loss", round(float(test_loss), 3), "test accuracy", round(float(test_acc), 3))

probs = clf.predict(X_test[:5], verbose=0).ravel()
print("P(signal)", np.round(probs, 3))
print("labels   ", (probs >= 0.5).astype(int))
"""
    ),
    code(
        """
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("binary cross-entropy")
plt.title("Watch val_loss — if it rises while train falls, you are overfitting")
plt.legend()
plt.show()
"""
    ),
    md(
        """
Accuracy on this balanced-ish toy is fine as a *printed* metric. On the real ticket queue (~5% positives) it is not. See [class imbalance](KERAS.md#class-imbalance) and section 6 below.
"""
    ),
    md(
        """
## 3. MNIST convnet (official example)

Notes: [KERAS.html — MNIST convnet](KERAS.html#mnist-convnet).

Adapted from Chollet’s [Simple MNIST convnet](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py) in keras-team/keras-io. Original runs 15 epochs and reports ~99% test accuracy. Here we use **2 epochs** so the cell is a demo, not a overnight job. Increase `epochs` to match the official notebook.
"""
    ),
    code(
        """
num_classes = 10
input_shape = (28, 28, 1)

(x_train, y_train_int), (x_test, y_test_int) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255
x_test = x_test.astype("float32") / 255
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)
y_train_cat = keras.utils.to_categorical(y_train_int, num_classes)
y_test_cat = keras.utils.to_categorical(y_test_int, num_classes)
print("x_train", x_train.shape, "train samples", x_train.shape[0])
"""
    ),
    code(
        """
cnn = keras.Sequential(
    [
        keras.Input(shape=input_shape),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ]
)
cnn.summary()
cnn.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
cnn.fit(
    x_train,
    y_train_cat,
    batch_size=128,
    epochs=2,
    validation_split=0.1,
    verbose=2,
)
score = cnn.evaluate(x_test, y_test_cat, verbose=0)
print("test loss", round(float(score[0]), 4), "test accuracy", round(float(score[1]), 4))
"""
    ),
    md(
        """
## 4. Functional API (multi-input / non-linear graphs)

Notes: [KERAS.html — Functional API](KERAS.html#functional-api).

From the official [Functional API guide](https://keras.io/guides/functional_api/). Use this when Sequential is not enough: two inputs, a skip connection, or a model that is a graph rather than a list.

The MNIST vector version below is the guide’s “train, evaluate, infer” pattern with `SparseCategoricalCrossentropy`.
"""
    ),
    code(
        """
inputs = keras.Input(shape=(784,), name="flat_digits")
x = layers.Dense(64, activation="relu")(inputs)
x = layers.Dense(64, activation="relu")(x)
outputs = layers.Dense(10)(x)
fn = keras.Model(inputs, outputs, name="mnist_functional")
fn.summary()

x_tr = x_train.reshape(len(x_train), 784)
x_te = x_test.reshape(len(x_test), 784)
fn.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer="rmsprop",
    metrics=["accuracy"],
)
fn.fit(x_tr, y_train_int, batch_size=64, epochs=1, validation_split=0.2, verbose=2)
print("test", fn.evaluate(x_te, y_test_int, verbose=0))
"""
    ),
    md(
        """
## 5. Callbacks: early stopping and checkpoints

Notes: [KERAS.html — Callbacks](KERAS.html#callbacks-early-stopping-and-checkpoints).

From the training guide and [Writing your own callbacks](https://keras.io/guides/writing_your_own_callbacks/). Pass a list to `fit`. `EarlyStopping` is the usual regularizer when val loss bottoms out; `ModelCheckpoint` writes a `.keras` file.
"""
    ),
    code(
        """
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ModelCheckpoint(
        "mnist_functional.keras",
        monitor="val_loss",
        save_best_only=True,
    ),
]
fn.fit(
    x_tr,
    y_train_int,
    batch_size=64,
    epochs=8,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=2,
)
loaded = keras.models.load_model("mnist_functional.keras")
print("reloaded test", loaded.evaluate(x_te, y_test_int, verbose=0))
"""
    ),
    md(
        """
## 6. Overfitting on purpose

Notes: [KERAS.html — Overfitting on purpose](KERAS.html#overfitting-on-purpose).

A wide net on few labeled rows memorizes. That is the ticket-classifier risk: many TF–IDF or embedding features, few expert labels ([overfitting notes](KERAS.md#overfitting-and-generalization)).

Below: 40 training points, a 128-unit hidden layer, 80 epochs, no regularization — then the same data with dropout + early stopping.
"""
    ),
    code(
        """
n_small = 40
Xs, ys = X_train[:n_small], y_train[:n_small]


def make_wide():
    m = keras.Sequential(
        [
            layers.Input(shape=(3,)),
            layers.Dense(128, activation="relu"),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m


wide = make_wide()
h_over = wide.fit(Xs, ys, epochs=80, validation_data=(X_test, y_test), verbose=0)
print("overfit  train acc", round(h_over.history["accuracy"][-1], 3),
      "val acc", round(h_over.history["val_accuracy"][-1], 3))
print("trainable params", wide.count_params(), "on", n_small, "rows")

reg = keras.Sequential(
    [
        layers.Input(shape=(3,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ]
)
reg.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
h_reg = reg.fit(
    Xs,
    ys,
    epochs=80,
    validation_data=(X_test, y_test),
    callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
    verbose=0,
)
print("regularized last val acc", round(h_reg.history["val_accuracy"][-1], 3))
"""
    ),
    md(
        """
## 7. Imbalanced metrics (the ticket-queue scorecard)

Notes: [KERAS.html — Imbalanced metrics](KERAS.html#imbalanced-metrics).

A 95% accurate “always negative” model catches **zero** safety signals. Use precision, recall, F1/F2, and **PR AUC** as the headline ranking metric ([evaluating the Keras classifier](KERAS.md#evaluating-the-keras-classifier)).

Sklearn’s `average_precision_score` is Average Precision (AP), a close cousin of trapezoidal PR AUC — report which one you used.
"""
    ),
    code(
        """
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Reuse the section-2 classifier. Threshold 0.5 for the confusion matrix.
y_prob = clf.predict(X_test, verbose=0).ravel()
y_hat = (y_prob >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, y_hat, labels=[0, 1]).ravel()
print({"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)})
print("precision", round(precision_score(y_test, y_hat, zero_division=0), 3))
print("recall   ", round(recall_score(y_test, y_hat, zero_division=0), 3))
print("F1       ", round(f1_score(y_test, y_hat, zero_division=0), 3))
print("F2       ", round(fbeta_score(y_test, y_hat, beta=2, zero_division=0), 3))
print("ROC AUC  ", round(roc_auc_score(y_test, y_prob), 3))
print("AP (PR)  ", round(average_precision_score(y_test, y_prob), 3),
      "  prevalence", round(float(y_test.mean()), 3))
"""
    ),
    md(
        """
Lower the threshold to raise recall (more alerts, more false positives). Raise it to raise precision. Pick the cutoff on **validation**, then quote test metrics at that frozen cutoff.
"""
    ),
    code(
        """
print(f"{'thr':>6}  {'TP':>4}  {'FP':>4}  {'prec':>6}  {'rec':>6}")
for thr in (0.9, 0.7, 0.5, 0.4, 0.2):
    pred = (y_prob >= thr).astype(int)
    tp_ = int(((pred == 1) & (y_test == 1)).sum())
    fp_ = int(((pred == 1) & (y_test == 0)).sum())
    prec = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
    rec = tp_ / max(int(y_test.sum()), 1)
    print(f"{thr:6.2f}  {tp_:4d}  {fp_:4d}  {prec:6.3f}  {rec:6.3f}")
"""
    ),
    md(
        """
## 8. Save and reload

Notes: [KERAS.html — Save and reload](KERAS.html#save-and-reload).

Keras 3 wants the **`.keras`** zip format (`model.save("name.keras")`), not the legacy HDF5 path, unless you have a reason. Same as the TensorFlow page in the notes.
"""
    ),
    code(
        """
clf.save("safety_signal.keras")
again = keras.models.load_model("safety_signal.keras")
print(np.round(again.predict(X_test[:3], verbose=0).ravel(), 3))
"""
    ),
    md(
        """
## Next

You have finished the numbered path. The [Patient Safety Signal Detector](KERAS.html#patient-safety-signal-detector) pages in the HTML are the product-shaped version of the binary net from §2.

- Re-read [KERAS.html](KERAS.html#learning-outline) if a step still feels thin.
- Run the full MNIST convnet (15 epochs) from [mnist_convnet.py](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py).
- Structured / mixed-type tables: [structured_data_classification_from_scratch.py](https://github.com/keras-team/keras-io/blob/master/examples/structured_data/structured_data_classification_from_scratch.py).
- Transfer learning: [keras.io/guides/transfer_learning](https://keras.io/guides/transfer_learning/).
- 150+ domain notebooks: [keras.io/examples](https://keras.io/examples/).
"""
    ),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nb["cells"] = CELLS
    nbf.write(nb, OUT)
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(CELLS)} cells)")


if __name__ == "__main__":
    main()
