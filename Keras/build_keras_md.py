#!/usr/bin/env python3
"""Assemble Keras/KERAS.md from Keras-related slices of MACHINE_LEARNING/ML.md."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML = ROOT / "MACHINE_LEARNING" / "ML.md"
OUT = Path(__file__).resolve().parent / "KERAS.md"

# 1-indexed inclusive start, exclusive end (the next section's first line).
SECTIONS: list[tuple[int, int]] = [
    (2224, 2441),  # Keras
    (2441, 2506),  # TensorFlow
    (2632, 2725),  # Which Library When
    (915, 1200),  # Cross entropy, loss, gradient descent, softmax
    (3683, 4172),  # Deep learning → Deep Learning Libraries
    (1487, 1608),  # Overfitting and trainable params
    (5079, 5562),  # Classification metrics used to score Keras models
    (6842, 6890),  # Patient-safety Keras pipeline intro
    (7228, 7280),  # Embeddings plus a neural network
    (7630, 7702),  # Evaluating the Keras classifier
]

FRONT = r'''# Keras companion

This file is the notes. [KERAS.ipynb](KERAS.ipynb) is where you run the code. They use the same section numbers (0 through 8). Read a section here, then run that section in the notebook. Later notebook cells reuse variables from earlier cells (`model`, `clf`, the MNIST images, `fn`), so run them in order.

This HTML is a companion to the [Machine Learning](../MACHINE_LEARNING/ML.md) book. After section 8 you will find extra reference pages copied from that book. You do not need those extra pages to finish the notebook. Use them when you want a longer explanation of a word.

The notebook examples are short and run on a CPU. They are adapted from [keras-team/keras-io](https://github.com/keras-team/keras-io).

### Words used in this tutorial

| Word | Meaning |
| --- | --- |
| **Keras** | A Python library for building neural networks. |
| **Backend** | The engine that does the math. Keras can use TensorFlow, JAX, or PyTorch. This tutorial uses TensorFlow. Set the backend **before** `import keras`. |
| **Neural network / model** | Layers of math that turn input numbers into a score or a class. |
| **Layer** | One step of that math: multiply by **weights**, add a **bias**, maybe apply an activation. |
| **Weights / bias** | Numbers the model learns during training. They start random. |
| **Sequential** | A Keras model that is a Python list of layer objects (one math step each: `Dense`, `Conv2D`, …), run from first to last. |
| **Tensor** | A list or table of numbers (a NumPy array). **Shape** is the size in parentheses. For tabular data, Keras uses samples × features: `(2, 4)` means 2 examples (rows) and 4 features (columns) each. `(4,)` is a flat list of four numbers for one example. |
| **Dense** | A layer that connects every input number to every output unit. |
| **Activation** | A function applied after the layer math. **ReLU** turns negatives to 0. **Sigmoid** turns one number into a probability between 0 and 1. **Softmax** turns several scores into probabilities that add up to 1. |
| **compile** | Choose the **loss** (how to score a wrong guess) and the **optimizer** (how to change weights). Does not train. Does not use your data. |
| **fit** | Train: show labeled rows and update weights. |
| **Epoch** | One full pass through the training rows. |
| **Batch** | How many rows you show before each weight update. |
| **Validation** | Rows held out during `fit` so you can see if the model is only memorizing the training rows. |
| **evaluate** | Score labeled rows the model did not train on (loss and metrics). |
| **predict** | Output scores or probabilities for new rows. No labels needed. |
| **Loss** | A number for “how wrong was that guess?” Training tries to make loss smaller. |
| **Overfitting** | The model memorizes training rows and does worse on new rows. |
| **Callback** | Extra code Keras runs during `fit` (stop early, save a file). |
| **Functional API** | Another way to connect layers when Sequential is not enough (two inputs, a skip, or the same layer used twice). |

---

## Contents

### How to read this file

1. [Words used in this tutorial](#words-used-in-this-tutorial)
2. [Learning outline](#learning-outline)
3. [Further official reading](#further-official-reading)

### Hands-on path (read, then run)

0. [Setup and backend](#setup-and-backend) — notebook section0
1. [A Sequential stack](#a-sequential-stack) — notebook section1
    - [What Sequential is](#what-sequential-is)
    - [A plain stack of layers](#a-plain-stack-of-layers)
    - [Input tensor and output tensor](#input-tensor-and-output-tensor)
    - [What layer n can see](#what-layer-n-can-see)
    - [When Sequential is the wrong tool](#when-sequential-is-the-wrong-tool)
2. [Binary classification with compile, fit, evaluate, predict](#binary-classification-with-compile-fit-evaluate-predict) — notebook section2
3. [MNIST convnet](#mnist-convnet) — notebook section3
4. [Functional API](#functional-api) — notebook section4
    - [Residual (skip)](#residual-skip--sequential-cannot-do-this)
    - [Multi-input](#multi-input--sequential-cannot-do-this)
    - [Layer sharing](#layer-sharing--sequential-cannot-do-this)
5. [Callbacks: early stopping and checkpoints](#callbacks-early-stopping-and-checkpoints) — notebook section5
6. [Overfitting on purpose](#overfitting-on-purpose) — notebook section6
7. [Imbalanced metrics](#imbalanced-metrics) — notebook section7
8. [Save and reload](#save-and-reload) — notebook section8

### Keras API and backends

1. [Keras](#keras)
2. [TensorFlow](#tensorflow)
3. [Which Library When](#which-library-when)
4. [Deep Learning Libraries](#deep-learning-libraries)

### Training a net

1. [Deep Learning](#deep-learning)
2. [Loss Functions](#loss-functions)
3. [Cross Entropy](#cross-entropy)
4. [Gradient Descent](#gradient-descent)
5. [Softmax](#softmax)
6. [Activation Functions](#activation-functions)
7. [Step Functions](#step-functions)
8. [Shallow vs Wide vs Deep Networks](#shallow-vs-wide-vs-deep-networks)
9. [Overfitting and Generalization](#overfitting-and-generalization)
10. [Counting trainable parameters](#counting-trainable-parameters)

### Architectures

1. [Convolutional Neural Networks](#convolutional-neural-networks)
2. [RNNs](#rnns)
3. [GANs](#gans)

### Scoring a classifier

1. [Evaluation Metrics](#evaluation-metrics)
2. [Accuracy](#accuracy)
3. [Class Imbalance](#class-imbalance)
4. [Precision](#precision)
5. [Recall](#recall)
6. [Precision–Recall Tradeoff](#precisionrecall-tradeoff)
7. [F1 Score](#f1-score)
8. [F2 Score](#f2-score)
9. [PR AUC](#pr-auc)
10. [ROC AUC](#roc-auc)

### Patient-safety application

1. [Patient Safety Signal Detector](#patient-safety-signal-detector)
2. [Embeddings plus a neural network](#embeddings-plus-a-neural-network)
3. [Evaluating the Keras classifier](#evaluating-the-keras-classifier)

## Learning outline

[← Back to Contents](#contents)

Follow the **same numbers** in this HTML and in [KERAS.ipynb](KERAS.ipynb). Do not skip ahead in the notebook: later cells reuse objects from earlier ones (`model`, `clf`, MNIST arrays, `fn`).

| Step | Read here first | Then run in the notebook |
| --- | --- | --- |
| **0** | [Setup and backend](#setup-and-backend), [Keras](#keras), [TensorFlow](#tensorflow) | **0. Setup and backend** |
| **1** | [A Sequential stack](#a-sequential-stack), [What layer n can see](#what-layer-n-can-see), [When Sequential is the wrong tool](#when-sequential-is-the-wrong-tool), [Counting trainable parameters](#counting-trainable-parameters) | **1. A Sequential stack** |
| **2** | [Binary classification](#binary-classification-with-compile-fit-evaluate-predict), [Keras](#keras) (`compile` / `fit`), [Loss functions](#loss-functions), [Cross entropy](#cross-entropy), [Gradient descent](#gradient-descent) | **2. Binary classification with compile / fit / evaluate / predict** |
| **3** | [MNIST convnet](#mnist-convnet), [Convolutional neural networks](#convolutional-neural-networks), [Softmax](#softmax) | **3. MNIST convnet** |
| **4** | [Functional API](#functional-api) (residual / multi-input / layer sharing), [Shallow vs wide vs deep](#shallow-vs-wide-vs-deep-networks) | **4. Functional API** |
| **5** | [Callbacks](#callbacks-early-stopping-and-checkpoints), [Overfitting and generalization](#overfitting-and-generalization) | **5. Callbacks: early stopping and checkpoints** |
| **6** | [Overfitting on purpose](#overfitting-on-purpose), [Overfitting and generalization](#overfitting-and-generalization) | **6. Overfitting on purpose** |
| **7** | [Imbalanced metrics](#imbalanced-metrics), [Class imbalance](#class-imbalance), [Precision–recall tradeoff](#precisionrecall-tradeoff), [Evaluating the Keras classifier](#evaluating-the-keras-classifier) | **7. Imbalanced metrics** |
| **8** | [Save and reload](#save-and-reload), [TensorFlow](#tensorflow) (`.keras` format) | **8. Save and reload** |

After section 8, the [Patient Safety Signal Detector](#patient-safety-signal-detector) pages apply the same 0/1 ticket model to a product example. Optional later reading: [RNNs](#rnns), [GANs](#gans), [Which library when](#which-library-when).

The path matches [keras.io Getting started](https://keras.io/getting_started/), the [Keras developer guides](https://keras.io/guides/), François Chollet’s *Deep Learning with Python* (2nd ed., especially ch. 3–4 and 7–8), Aurélien Géron’s *Hands-On Machine Learning* (Keras ANN / CNN chapters), and the official example notebooks in [keras-team/keras-io](https://github.com/keras-team/keras-io).

## Setup and backend

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **0. Setup and backend**.

A **backend** is the library that does the actual math. Keras 3 can use TensorFlow, JAX, or PyTorch. Install Keras plus one backend **before** you import Keras. This tutorial uses TensorFlow.

```bash
pip install --upgrade keras tensorflow matplotlib scikit-learn
```

Set the backend **before** `import keras`:

```python
import os
os.environ.setdefault("KERAS_BACKEND", "tensorflow")  # must run first

import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

print("keras", keras.__version__)
print("backend", keras.config.backend())
np.random.seed(0)
keras.utils.set_random_seed(0)
```

`keras.utils.set_random_seed(0)` makes random starting weights the same each run, so `summary()` and the first loss numbers match what you see here. More: [keras.io/getting_started](https://keras.io/getting_started/), [Keras](#keras), [TensorFlow](#tensorflow).

## A Sequential stack

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **1. A Sequential stack**.

### What Sequential is

A **layer** is one step of math, packaged as a Python object (for example `Dense(...)` or `Input(...)`). Incoming numbers are multiplied by that layer’s **weights**, a **bias** is added, and an [activation](#activation-functions) (such as ReLU) may be applied. One layer is not the whole model.

`Sequential` is Keras’s class for the simplest kind of neural network: a **Python list of those layer objects**, run from first to last. Each item in the list is one layer. Keras feeds data through item 0, then item 1, then item 2, and so on. Not a list of numbers. Not a list of tickets.

A **ticket** here is one made-up support-ticket example (one row of numbers).

The official Sequential guide ([sequential_model.py](https://github.com/keras-team/keras-io/blob/master/guides/sequential_model.py)) says:

> A Sequential model is a **plain stack of layers**, each with **one input tensor and one output tensor**. Layer *n* sees only the output of layer *n − 1*.

Here is what those words mean. The example is the `Sequential` model in [KERAS.ipynb](KERAS.ipynb) section **1. A Sequential stack** — the code cell that builds `model`. That cell takes four numbers per ticket:

```text
[3, 2, 40, 6]
 urgency=3, impact=2, word count=40, hours open=6
```

It runs a hidden layer with 2 units, and outputs one score.

**Plain stack.** You put those layer objects in a Python list (or call `.add(...)` in the same order). Keras runs the first object, then the second, then the third, and stops. One path only — it does not skip a layer or send the data down two paths at once. If you need forks, use the [Functional API](#functional-api) instead.

**Input tensor and output tensor.** “Tensor” here means a list or table of numbers (a NumPy array). The **input tensor** is the numbers you give a layer. The **output tensor** is the numbers the layer gives back.

In [KERAS.ipynb](KERAS.ipynb) section1 one ticket is that same array of four numbers. Keras writes the size as `(4,)`. Two tickets is a table with 2 rows and 4 columns:

```text
[[3, 2, 40, 6],
 [1, 1,  8, 1]]
```

Keras writes that size as `(2, 4)`. Details and `predict` are under [Input tensor and output tensor](#input-tensor-and-output-tensor).

Each layer takes **one** such array in and returns **one** such array out. So the whole Sequential model also takes one array in (the tickets) and returns one array out (the scores).

**Layer *n* sees only the output of layer *n − 1*.** Each layer is given only the numbers that the previous layer produced. It is not given the original ticket again, and it is not given outputs from earlier layers. The next heading shows this on that same `model` in [KERAS.ipynb](KERAS.ipynb) section1.

In that code cell, after `summary()`, `predict` runs one fake ticket (`shape (1, 4)`) and two tickets together (`shape (2, 4)`). The scores you get are meaningless until you train (step **2**). The weights are still random.

### What layer n can see

This section uses the same made-up example as [KERAS.ipynb](KERAS.ipynb) section **1**. One support ticket is four numbers:

```text
[3, 2, 40, 6]
 urgency=3, impact=2, word count=40, hours open=6
```

Those four fields are invented toy features for this tutorial — not something Keras invents. The notebook’s `model` is:

```python
model = keras.Sequential(
    [
        keras.Input(shape=(4,)),
        layers.Dense(2, activation="relu", name="hidden"),
        layers.Dense(1, name="logit"),
    ],
)
```

`Input(shape=(4,))` means: each example has those four numbers. For that one ticket, data moves through the list like this:

```text
Input(shape=(4,))     in:  [3, 2, 40, 6]
                      (urgency, impact, word count, hours open)

Dense(2, relu)        takes those 4 numbers
name="hidden"         produces 2 numbers

Dense(1)              takes those 2 numbers (not [3, 2, 40, 6])
name="logit"          produces 1 number (the score)
```

The last layer never sees `[3, 2, 40, 6]`. It only sees the two numbers the hidden layer produced.

You cannot tell Sequential “also give the last layer a copy of the original four numbers.” That kind of extra connection is a skip (residual). It needs the [Functional API](#functional-api).

`Input(shape=(4,))` does not learn anything. It only tells Keras each example has those four numbers. The layers with weights are `hidden` and `logit`. That is why `summary()` shows parameter counts on those two and none on the input.

### A plain stack of layers

A **layer** is one transformation: take numbers in, multiply by that layer’s weights, add a bias, optionally squash with an [activation](#activation-functions). A **stack** is several of those, in a list, run **in the order you wrote**.

**Plain** means the data has only one path: into the first layer, out of the last. No extra connections.

```text
example  →  layer 1  →  layer 2  →  layer 3  →  prediction
```

Each layer’s output is the next layer’s only input. The `model` in [KERAS.ipynb](KERAS.ipynb) section1 is 4 numbers → 2 ReLU units → 1 score. The CNN in [KERAS.ipynb](KERAS.ipynb) section3 is still Sequential because its layers also run in one order.

Same idea as the [Keras](#keras) page: `Sequential` means “run them in the order I wrote.” If you need a second path (a skip, a second input, a shared layer), that is no longer a stack — [When Sequential is the wrong tool](#when-sequential-is-the-wrong-tool).

### Input tensor and output tensor

A **ticket** here is a made-up support-ticket example used as toy data in the notebook. One ticket = one row = one example.

A **tensor** is a list or table of numbers. In this notebook it is a NumPy array. Keras calls it a tensor. Same numbers.

**Shape** is how many numbers sit along each side of that list or table. It is written in parentheses. Read shape left to right: outer to inner. The first number is the count of examples (rows). The second number is the count of features (columns) per example. That is the Keras / sklearn convention — samples first, features second — not a physics rule.

**One ticket** from [KERAS.ipynb](KERAS.ipynb) section1 — urgency 3, impact 2, 40 words, open 6 hours:

```python
np.array([3, 2, 40, 6], dtype="float32")
# shape (4,)   four numbers, one flat list
```

`(4,)` is a flat list of four numbers for **one** example. The comma is Python tuple syntax: `(4)` would mean the integer four; `(4,)` means a 1-D list of length 4.

Why **not** `(4, 1)`? That shape would mean 4 rows with 1 column — four examples, one number each. Wrong for this model, which needs four numbers **per** example.

**Two tickets** (what that cell calls `batch`):

```python
np.array(
    [
        [3, 2, 40, 6],   # ticket 1 (one example, four features)
        [1, 1,  8, 1],   # ticket 2
    ],
    dtype="float32",
)
# shape (2, 4)   2 examples (rows), 4 features (columns)
```

Read `(2, 4)` as **2 examples × 4 features**. Do not swap the axes: it is not “2 numbers and 4 tickets.” Axis 0 is always examples; axis 1 is features.

`predict` wants a **table** of examples, even when there is only one. So pass shape `(1, 4)` — 1 row, 4 columns — not the flat `(4,)`. That is why the notebook uses `np.array([[3, 2, 40, 6]])` (two brackets: one row inside a table).

| What you pass | Shape | Meaning |
| --- | --- | --- |
| `[3, 2, 40, 6]` | `(4,)` | flat list of four numbers for one example (not a table) |
| `[[3, 2, 40, 6]]` | `(1, 4)` | one example in a table (`predict` uses this) |
| two tickets | `(2, 4)` | two examples, four features each |
| 32 tickets | `(32, 4)` | what `fit` uses when you train on many rows |
| (wrong for this model) | `(4, 1)` | four examples with one feature each |

**Input tensor** = the numbers going **into** a layer. **Output tensor** = the numbers coming **out**.

For `hidden` (`Dense(2)`): four numbers go in, two numbers come out. Those two numbers are then the **only** input to `logit` (`Dense(1)`), which returns one score. If you passed two tickets, shapes are `(2, 4)` in, `(2, 2)` after hidden, `(2, 1)` after logit — one score per ticket.

`Input(shape=(4,))` means each **example** has four features. Do not put batch size (how many tickets) in that `shape`. `summary()` can print sizes only after Keras knows those four.

Each Sequential layer takes one array and returns one array. If a step needs two arrays (for example `layers.Add`), Sequential cannot do that step.

Two equivalent ways to build the stack — a list, or `add()` one layer at a time:

```python
model = keras.Sequential(
    [
        keras.Input(shape=(4,)),
        layers.Dense(2, activation="relu", name="hidden"),
        layers.Dense(1, name="logit"),
    ],
    name="tiny_sequential",
)
# same net:
model = keras.Sequential(name="tiny_sequential")
model.add(keras.Input(shape=(4,)))
model.add(layers.Dense(2, activation="relu", name="hidden"))
model.add(layers.Dense(1, name="logit"))
model.summary()
```

Specify `Input(shape=...)` so `summary()` works **before** you see data. Weights exist only after the input shape is known.

This is the same `model` as in [KERAS.ipynb](KERAS.ipynb) section1: 4 numbers in → 2 ReLU units → 1 score out.

### Counting parameters on that stack

For a `Dense` layer:

```text
parameters = (inputs × units) + units   # the last term is one bias per unit
```

On `model` in [KERAS.ipynb](KERAS.ipynb) section1:

```text
hidden Dense(2) on 4 inputs:  4×2 + 2 = 10
logit  Dense(1) on 2 inputs:  2×1 + 1 =  3
trainable from summary:                  13
```

`model.count_params()` should print 13. Same formula as [counting trainable parameters](#counting-trainable-parameters).

### When Sequential is the wrong tool

Sequential only runs a list of layers. Use the [Functional API](#functional-api) instead if you need any of these three things (from the Sequential guide):

**Residuals (skip connections).** You want a later layer to add an earlier result back in: `output = F(x) + x`. Sequential cannot keep `x` and bring it back. Every layer only gets the previous layer’s output.

```text
Sequential:     x → Dense → Dense → Dense      (one line)

Skip:           x → Dense → Dense ─┐
                └──────────────────(+)→          (x is used twice)
```

**More than one input.** For example an image and three ticket fields, or a title and a body. Sequential allows **one** `Input`.

**Layer sharing.** You want the same `Dense` (same weights) applied to two different inputs. Sequential creates each layer once, in order, and calls it once.

If the model is a list of layers, Sequential is enough. If some layer needs two inputs, or you reuse a layer, use the Functional API — after you have run [KERAS.ipynb](KERAS.ipynb) sections 1 and 2.

Official source: [The Sequential model](https://keras.io/guides/sequential_model/).

## Binary classification with compile, fit, evaluate, predict

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **2. Binary classification with compile / fit / evaluate / predict**.

This section **trains** a model. Each row is a made-up support ticket with three numbers: urgency, impact, and word count. The label is **0** (not a patient-safety signal) or **1** (is a signal).

The last layer uses **sigmoid**, which turns one number into a probability between 0 and 1. The **loss** (how wrong a guess is) is [binary cross-entropy](#cross-entropy), the usual choice for a 0/1 problem.

```python
clf = keras.Sequential(
    [
        layers.Input(shape=(3,)),
        layers.Dense(8, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ]
)
clf.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = clf.fit(
    X_train, y_train,
    epochs=25, batch_size=16, validation_split=0.2, verbose=0,
)
test_loss, test_acc = clf.evaluate(X_test, y_test, verbose=0)
probs = clf.predict(X_test[:5], verbose=0).ravel()
```

Four calls, in order:

1. **Build the layers** (`Sequential`) — Keras creates random weights. No ticket data yet.
2. **`compile`** — choose the [loss](#loss-functions) and the optimizer (here Adam). Still no ticket data.
3. **`fit`** — show the training rows 25 times (`epochs=25`), 16 rows at a time (`batch_size=16`), and update weights. `validation_split=0.2` holds out 20% of those rows to check for [overfitting](#overfitting-and-generalization).
4. **`evaluate` / `predict`** — score tickets the model did not train on, or output probabilities.

Plot `history.history["loss"]` (training) against `history.history["val_loss"]` (held-out). If held-out loss goes up while training loss goes down, the model is memorizing.

**Accuracy** is the fraction of rows the model got right. On this made-up data, positives are common enough that accuracy is a fair printout. On a real queue where only about 5% of tickets are signals, a model that always says “no” would be 95% accurate and catch nothing. That is section **7**.

Official source: [Training & evaluation with the built-in methods](https://keras.io/guides/training_with_built_in_methods/).

## MNIST convnet

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **3. MNIST convnet**.

**MNIST** is a set of 28×28 grayscale pictures of handwritten digits 0–9. Each pixel is a number from 0 to 255. The notebook divides by 255 so pixels are between 0 and 1. `expand_dims` adds a color channel so the shape is `(28, 28, 1)` (height, width, 1 channel). `to_categorical` turns a label like `3` into a length-10 list `[0,0,0,1,0,0,0,0,0,0]`.

This is still a Sequential model: a list of layer objects. The layers work on a grid instead of a short list of ticket fields.

```python
cnn = keras.Sequential(
    [
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ]
)
cnn.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
```

What each layer does:

- **`Conv2D`** looks at a small 3×3 patch of the image at a time (a filter), not all 784 pixels at once.
- **`MaxPooling2D`** shrinks the image by keeping the largest number in each 2×2 block.
- **`Flatten`** turns the remaining grid into one long list of numbers.
- **`Dropout(0.5)`** randomly turns off half the units during training so the model cannot rely on one unit. Off at `predict` time.
- **`Dense(10, softmax)`** outputs 10 probabilities that add up to 1, one per digit. See [softmax](#softmax).

The loss is **categorical cross-entropy** (usual for “which of 10 classes?” when labels are those length-10 lists).

The notebook trains for **2** epochs so the cell finishes quickly. The official example uses 15 and reports about 99% test accuracy: [Simple MNIST convnet](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py). Raise `epochs` if you want that number.

## Functional API

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **4. Functional API**.

Use this when Sequential is not enough. Sequential only runs a list. The **Functional API** lets you connect layers in other ways: two different inputs, a skip (use an earlier result again), or the same layer used on two inputs. You name an input, call layers like functions (`layer(x)`), then wrap the first input and the last output in `keras.Model`.

### The MNIST example in [KERAS.ipynb](KERAS.ipynb) section 4

That cell is still a straight list of layers (you could have written it Sequential). It is there to show Functional **syntax**. Each MNIST image is flattened to 784 numbers (28×28). Labels stay as integers `0` through `9` (not the length-10 lists from section 3).

`SparseCategoricalCrossentropy(from_logits=True)` means two things:

- **Sparse:** the label is one integer (`3`), not `[0,0,0,1,…]`.
- **from_logits=True:** the last layer outputs raw scores, not probabilities. Do not put softmax on that last layer.

```python
inputs = keras.Input(shape=(784,), name="flat_digits")
x = layers.Dense(64, activation="relu")(inputs)
x = layers.Dense(64, activation="relu")(x)
outputs = layers.Dense(10)(x)
fn = keras.Model(inputs, outputs, name="mnist_functional")
fn.compile(
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer="rmsprop",
    metrics=["accuracy"],
)
```

### Residual (skip) — Sequential cannot do this

Save an earlier result and add it to a later result. `layers.Add` needs **two** arrays. Sequential can only pass one array to the next layer.

```python
inputs = keras.Input(shape=(32,))
x = layers.Dense(32, activation="relu")(inputs)
skip = x
x = layers.Dense(32, activation="relu")(x)
x = layers.Add()([x, skip])          # later result + earlier result
outputs = layers.Dense(1)(x)
residual = keras.Model(inputs, outputs)
```

### Multi-input — Sequential cannot do this

Two `Input`s (an image and three ticket numbers), joined later. `keras.Model` takes a **list** of inputs:

```python
img = keras.Input(shape=(28, 28, 1), name="image")
meta = keras.Input(shape=(3,), name="urgency_impact_words")
h_img = layers.Flatten()(img)
h_img = layers.Dense(16, activation="relu")(h_img)
h_meta = layers.Dense(8, activation="relu")(meta)
h = layers.Concatenate()([h_img, h_meta])
out = layers.Dense(1, activation="sigmoid")(h)
two_in = keras.Model([img, meta], out)
```

### Layer sharing — Sequential cannot do this

One `Dense` object, called twice, **same weights**:

```python
shared = layers.Dense(32, activation="relu")
a_in = keras.Input(shape=(10,))
b_in = keras.Input(shape=(10,))
keras.Model([a_in, b_in], layers.Concatenate()([shared(a_in), shared(b_in)]))
```

Official source: [The Functional API](https://keras.io/guides/functional_api/). For writing your own training step, see [Making new layers & models via subclassing](https://keras.io/guides/making_new_layers_and_models_via_subclassing/).

## Callbacks: early stopping and checkpoints

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **5. Callbacks: early stopping and checkpoints**.

A **callback** is extra code Keras runs during `fit`. Pass a Python list to `fit(..., callbacks=...)`. [KERAS.ipynb](KERAS.ipynb) section 5 uses both of these on the Functional MNIST model:

```python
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
fn.fit(..., epochs=8, validation_split=0.2, callbacks=callbacks)
loaded = keras.models.load_model("mnist_functional.keras")
```

- **`EarlyStopping`** — if the validation loss does not get better for `patience` epochs, stop. `restore_best_weights=True` puts back the weights from the best epoch. This limits [overfitting](#overfitting-and-generalization).
- **`ModelCheckpoint`** — write a `.keras` file when validation loss improves (`save_best_only=True`). Load it later with `load_model`. Saving is also section **8**.

Official sources: the training guide and [Writing your own callbacks](https://keras.io/guides/writing_your_own_callbacks/).

## Overfitting on purpose

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **6. Overfitting on purpose**.

**Overfitting** means the model memorizes the training rows and does worse on new rows. A wide model (many units) trained on few labeled rows will do this. That is the risk for a real ticket classifier: many input numbers, few expert labels.

[KERAS.ipynb](KERAS.ipynb) section 6 trains **two** models on the same **40** tickets, 80 epochs, 128 hidden units:

1. **No extra protection** — training accuracy goes up; accuracy on held-out tickets lags. `wide.count_params()` next to `n_small = 40` shows “many weights, few rows.”
2. **Dropout(0.5) + EarlyStopping** — same size model, but half the hidden units are randomly turned off during training, and training stops if validation loss stalls. This usually memorizes less.

See also [overfitting and generalization](#overfitting-and-generalization) and [counting trainable parameters](#counting-trainable-parameters).

## Imbalanced metrics

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **7. Imbalanced metrics**.

If 95% of tickets are not signals, a model that always predicts “not a signal” is 95% **accurate** and catches **zero** real signals. After you have probabilities from section **2**, use these numbers instead:

- **[Precision](#precision):** of the tickets we flagged, what fraction were real signals?
- **[Recall](#recall):** of the real signals, what fraction did we flag?
- **[F1](#f1-score) / [F2](#f2-score):** blends of precision and recall. F2 cares more about recall (missing a signal is worse).
- **[PR AUC](#pr-auc):** how well the model ranks real signals above the rest, across all cutoffs. Use this as the main ranking number. [ROC AUC](#roc-auc) is secondary.

[KERAS.ipynb](KERAS.ipynb) section 7 reuses `clf` from section 2. A **threshold** of 0.5 means: probability ≥ 0.5 counts as “signal.” It prints a confusion matrix:

- **TP** true positive — flagged, and it was a signal
- **FP** false positive — flagged, but it was not
- **FN** false negative — missed a real signal
- **TN** true negative — correctly left unflagged

Then it prints precision, recall, F1, F2, ROC AUC, and sklearn `average_precision_score` (Average Precision, a close match to PR AUC — say which one you used).

Then it tries thresholds `0.9, 0.7, 0.5, 0.4, 0.2`. A **lower** threshold flags more tickets (higher recall, more false alarms). A **higher** threshold flags fewer (higher precision, more missed signals). Pick the cutoff on **validation** rows, then report test numbers at that same cutoff. See [class imbalance](#class-imbalance), [precision–recall tradeoff](#precisionrecall-tradeoff), and [evaluating the Keras classifier](#evaluating-the-keras-classifier).

## Save and reload

[← Back to Contents](#contents)

**Then run:** [KERAS.ipynb](KERAS.ipynb) section **8. Save and reload**.

Save the trained model to a **`.keras`** file (a zip file Keras 3 expects). An older `.h5` format still exists; use `.keras` unless you have a reason not to.

```python
clf.save("safety_signal.keras")
again = keras.models.load_model("safety_signal.keras")
again.predict(X_test[:3], verbose=0)
```

You do not rebuild the layers after `load_model`. Same idea as the [TensorFlow](#tensorflow) page and [keras.io serialization](https://keras.io/guides/serialization_and_saving/). Section **5** already saved `mnist_functional.keras` with `ModelCheckpoint`.

## Further official reading

[← Back to Contents](#contents)

| Source | Use it for |
| --- | --- |
| [keras.io/getting_started](https://keras.io/getting_started/) | Install, backends, Keras 2 vs 3 |
| [keras.io/guides](https://keras.io/guides/) | Sequential, Functional, `fit`, callbacks, saving, transfer learning |
| [keras.io/examples](https://keras.io/examples/) | 150+ Colab notebooks (vision, NLP, structured, generative) |
| [keras-team/keras-io](https://github.com/keras-team/keras-io) | Source `.py` / `.ipynb` for every guide and example |
| [keras-team/keras](https://github.com/keras-team/keras) | Library source; Keras 3 multi-backend |
| Chollet, *Deep Learning with Python* 2e | Conceptual path this outline follows |
| Géron, *Hands-On Machine Learning* 3e | Keras ANNs, training deep nets, CNNs, RNNs |
| DeepLearning.AI TensorFlow Developer | Video labs that still map onto `tf.keras` / Keras 3 |
| [structured_data_classification_from_scratch.py](https://github.com/keras-team/keras-io/blob/master/examples/structured_data/structured_data_classification_from_scratch.py) | Mixed-type tables after you finish the notebook |
| [keras.io transfer learning](https://keras.io/guides/transfer_learning/) | Freeze a conv base, train a new head |

The pages below (from [Keras](#keras) onward) are copied from the main [Machine Learning](../MACHINE_LEARNING/ML.md) book. You do not need them to finish [KERAS.ipynb](KERAS.ipynb). Use them when you want a longer explanation of a word (loss, softmax, precision, and so on).

---

'''

def slice_lines(lines: list[str], start: int, end: int) -> str:
    return "".join(lines[start - 1 : end - 1]).rstrip() + "\n\n"


def main() -> None:
    lines = ML.read_text(encoding="utf-8").splitlines(True)
    parts = [FRONT]
    for start, end in SECTIONS:
        parts.append(slice_lines(lines, start, end))
    text = "".join(parts)
    # In this file, "Back to Contents" should stay in-page.
    OUT.write_text(text, encoding="utf-8")
    print(f"Wrote {OUT} ({len(text):,} chars, {text.count(chr(10)):,} lines)")


if __name__ == "__main__":
    main()
