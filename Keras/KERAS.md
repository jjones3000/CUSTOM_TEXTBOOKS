# Keras

A Keras companion to [Machine Learning](../MACHINE_LEARNING/ML.md). The pages after the outline are the Keras-related material from that book (the Sequential API, backends, depth and width, activations, overfitting, and how the patient-safety ticket net is scored). Links that are not defined here (pandas, scikit-learn, TF–IDF, the full codebook) live in the main book.

Work through this file in outline order. Run the examples in [KERAS.ipynb](KERAS.ipynb). That notebook is a tutorial stitched from official [keras-team/keras-io](https://github.com/keras-team/keras-io) guides and examples.

---

## Contents

### Learning outline

This path follows [keras.io Getting started](https://keras.io/getting_started/), the [Keras developer guides](https://keras.io/guides/), François Chollet’s *Deep Learning with Python* (2nd ed., especially ch. 3–4 and 7–8), Aurélien Géron’s *Hands-On Machine Learning* (the Keras ANN / CNN / sequence chapters), DeepLearning.AI’s *TensorFlow Developer* and *Introduction to TensorFlow* courses, and the official example notebooks in [keras-team/keras-io](https://github.com/keras-team/keras-io).

**0. Setup**

1. Install Keras 3: `pip install --upgrade keras` plus one backend (`tensorflow`, `jax`, or `torch`). See [keras.io/getting_started](https://keras.io/getting_started/).
2. Pick the backend **before** `import keras` (`KERAS_BACKEND` or `os.environ["KERAS_BACKEND"]`). This book’s examples use TensorFlow, which still provides `tensorflow.keras` as in the [Keras](#keras) page.
3. Confirm `import keras; print(keras.__version__)`.

**1. What a net is (Chollet ch. 2–3; Géron “ANN with Keras”)**

1. [Deep Learning](#deep-learning) — layers, weights, the training loop.
2. [Loss functions](#loss-functions), [cross entropy](#cross-entropy), [gradient descent](#gradient-descent), [softmax](#softmax) — what `compile` actually attaches.
3. [Activation functions](#activation-functions) and [step functions](#step-functions).
4. [Shallow vs wide vs deep](#shallow-vs-wide-vs-deep-networks) — how you spend capacity.

**2. The Keras API (Chollet ch. 4 and 7; keras.io Sequential + training guides)**

1. [Keras](#keras) — `Sequential`, `compile`, `fit`, `evaluate`, `predict`, `summary`.
2. [TensorFlow](#tensorflow) — the usual engine; `.keras` save format.
3. [Which library when](#which-library-when) — Keras vs sklearn vs PyTorch.
4. Official guide: [The Sequential model](https://keras.io/guides/sequential_model/) (`keras-io/guides/sequential_model.py`).
5. Official guide: [Training & evaluation with the built-in methods](https://keras.io/guides/training_with_built_in_methods/).
6. Official guide: [The Functional API](https://keras.io/guides/functional_api/) — multiple inputs, residuals, non-linear graphs.
7. Official guide: [Making new layers & models via subclassing](https://keras.io/guides/making_new_layers_and_models_via_subclassing/).

**3. Regularization and debugging (Chollet ch. 5; keras.io callbacks / saving)**

1. [Overfitting and generalization](#overfitting-and-generalization) — train / val / test.
2. [Counting trainable parameters](#counting-trainable-parameters) — `model.summary()`.
3. Dropout, early stopping, `validation_split` (see the Keras page and [callbacks](https://keras.io/guides/writing_your_own_callbacks/)).
4. [Serialization & saving](https://keras.io/guides/serialization_and_saving/) — `model.save("name.keras")`.

**4. Architectures by data type (Chollet ch. 8–12; keras.io/examples)**

1. [Convolutional neural networks](#convolutional-neural-networks) — images. Official example: [Simple MNIST convnet](https://github.com/keras-team/keras-io/blob/master/examples/vision/mnist_convnet.py).
2. [RNNs](#rnns) — sequences. Then Keras `LSTM` / `GRU` in the examples gallery.
3. Text: `Embedding` + `LSTM` or a small Transformer; see keras.io NLP examples.
4. Tabular: Dense net on numeric features (the 3-feature safety-signal toy on the Keras page). Official example: [Structured data classification from scratch](https://github.com/keras-team/keras-io/blob/master/examples/structured_data/structured_data_classification_from_scratch.py).
5. [GANs](#gans) — generative (optional).
6. Transfer learning: freeze a conv base, train a new head ([keras.io transfer learning](https://keras.io/guides/transfer_learning/)).

**5. Scoring a classifier (this book’s ticket net)**

1. [Accuracy](#accuracy) is the wrong headline when positives are rare — [class imbalance](#class-imbalance).
2. [Precision](#precision), [recall](#recall), [precision–recall tradeoff](#precisionrecall-tradeoff).
3. [F1](#f1-score), [F2](#f2-score).
4. [PR AUC](#pr-auc) primary, [ROC AUC](#roc-auc) secondary.
5. [Evaluating the Keras classifier](#evaluating-the-keras-classifier) — the twelve-line report.
6. [Embeddings plus a neural network](#embeddings-plus-a-neural-network) — when a Dense head on vectors is (and is not) justified.

**6. The patient-safety application**

1. [Patient Safety Signal Detector](#patient-safety-signal-detector) — binary Keras pipeline on concatenated ticket text.
2. Compare the net to LinearSVC on [PR AUC](#pr-auc), not only ROC AUC.
3. Keep the codebook / scoring prompt as the product classifier; the net is a baseline or first pass.

**7. Further official reading**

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

### Pages taken from the machine-learning book

1. [Keras](#keras)
2. [TensorFlow](#tensorflow)
3. [Which Library When](#which-library-when)
4. [Cross Entropy](#cross-entropy)
5. [Loss Functions](#loss-functions)
6. [Gradient Descent](#gradient-descent)
7. [Softmax](#softmax)
8. [Deep Learning](#deep-learning)
9. [Shallow vs Wide vs Deep Networks](#shallow-vs-wide-vs-deep-networks)
10. [Activation Functions](#activation-functions)
11. [Step Functions](#step-functions)
12. [RNNs](#rnns)
13. [Convolutional Neural Networks](#convolutional-neural-networks)
14. [GANs](#gans)
15. [Deep Learning Libraries](#deep-learning-libraries)
16. [Overfitting and Generalization](#overfitting-and-generalization)
17. [Accuracy](#accuracy)
18. [Class Imbalance](#class-imbalance)
19. [Precision](#precision)
20. [Recall](#recall)
21. [Precision–Recall Tradeoff](#precisionrecall-tradeoff)
22. [F1 Score](#f1-score)
23. [F2 Score](#f2-score)
24. [PR AUC](#pr-auc)
25. [ROC AUC](#roc-auc)
26. [Patient Safety Signal Detector](#patient-safety-signal-detector)
27. [Embeddings plus a neural network](#embeddings-plus-a-neural-network)
28. [Evaluating the Keras classifier](#evaluating-the-keras-classifier)

---

## Keras

[← Back to Contents](#contents)

### What it is

**Keras** is a **high-level** API for **neural networks**. A neural network (people often shorten this to “net”) is a **stack of layers** — multiply the inputs by weights, add a bias, apply an activation, repeat. You describe the layers, call `compile`, then `fit`. Keras runs this loop for you on every training batch:

```text
    forward pass  →  loss  →  backward pass  →  optimizer
```

**Where the first guess comes from.** That stack of layers is just arithmetic: *input × current weights → output*. The first time you call `fit`, those weights are **random** (or a default init). The forward pass still produces a number — *P*(safety signal) = 0.47 or whatever — because multiplying by random weights is legal math. It is a **guess**, not a trained prediction. The Excel file and the annotator labels are not “already inside” the layers. They are used **after** the guess, as the answer key.

```text
    Start:   weights = random junk
             forward(urgency, impact, n_words)  →  0.47     ← a number, usually wrong

    Then:    compare 0.47 to the annotator's 0/1 label (loss)
             fix the weights a little (backward + optimizer)

    Later:   same forward formula, better weights  →  0.81
             that is a trained prediction
```

The four steps, in order:

1. **Forward pass** — Run the current formula. Output a guess. Works with random weights or trained ones; only the *quality* of the guess changes.
2. **Loss** — You need a true label here. Subtract (in the log-loss sense) “what we guessed” from “what the annotator marked.” This is how the random guess gets graded. **Train rows** have labels, so this step runs during `fit`. A brand-new ServiceNow incident with no annotator label yet has nothing to compare: skip loss and stop after the forward pass (`predict`).
3. **Backward pass** — From that grade, compute how to change each weight (gradients).
4. **Optimizer** — Apply the change. Weights are slightly less junk.

Repeat on the **training** set. After many rounds the *same* forward pass is now using decent weights — that is all “trained” means.

Test data is a second labeled pile you **do not** use in steps 3–4. You may run forward + loss there once to *score* the finished model. You do not need test data for the model to be able to guess.

**Describe the layers, `compile`, then `fit` — what each call actually does**

These are three separate Python calls. Only the last one sees your rows of data.

**1. Describe the layers.** You write a list of layer objects. A **layer** is one transformation: take a vector in, multiply by that layer’s weight matrix, add a bias, optionally squash with an [activation](#activation-functions). `Sequential` means “run them in the order I wrote.”

```python
model = keras.Sequential([
    layers.Input(shape=(3,)),              # urgency, impact, n_words
    layers.Dense(8, activation="relu"),    # 8 units: 8 numbers out
    layers.Dense(1, activation="sigmoid"), # 1 number: P(safety signal)
])
```

- `Input(shape=(3,))` is not a learned layer. It announces “every example is a length-3 vector” (urgency, impact, word count). That **3** must match how many feature columns you will pass later. It does not load the Excel file.
- `Dense(8)` means **fully connected**: each of the 3 inputs is wired to each of 8 **units**. A unit is one output slot in that layer. `relu` zeroes negatives and passes positives.
- `Dense(1, activation="sigmoid")` collapses those 8 numbers to **one** value between 0 and 1 — the guess for “annotators would mark this as a patient-safety signal.”

At this point Keras has **allocated** the weight arrays (still random). It has not seen a single row. `model.summary()` prints the shapes so you can check the wiring.

**2. `compile`.** This does **not** take `X` or `y`. It does **not** train. It attaches the **grading and update rules** you want `fit` to use later:

```python
model.compile(
    optimizer="adam",              # how to change weights (Adam ≈ fancy gradient descent)
    loss="binary_crossentropy",    # how to score a guess against a 0/1 label
    metrics=["accuracy"],          # extra numbers to print; not used to update weights
)
```

Same `compile` call for **any** annotated export that fits this architecture: 80 incidents or 8,000, as long as each row still has 3 numeric features and a 0/1 safety-signal label. `compile` does not depend on *which* tickets are in the Excel file.

`compile` **does** depend on the **kind of problem**, because that is what you typed in:

| If the annotator label is… | Last layer | `loss=` |
| --- | --- | --- |
| Safety signal / not (0 or 1) | `Dense(1, activation="sigmoid")` | `"binary_crossentropy"` |
| Signal type (0=`none`, 1=`med_error`, 2=`allergy_conflict`, 3=`missing_info`) | `Dense(4, activation="softmax")` | `"sparse_categorical_crossentropy"` |
| Several flags at once (multi-hot: allergy + missing info, …) | `Dense(K, activation="sigmoid")` | `"binary_crossentropy"` |
| A number (e.g. days until review) | `Dense(1)` (no sigmoid) | `"mse"` |

Wrong pairing (softmax last layer + binary loss, or `Input(shape=(3,))` but `X` has 5 columns) fails at `fit`, not because `compile` read the Excel — `compile` never saw it.

**3. `fit`.** This **is** training. You hand over the feature matrix and the labels. Keras loops: forward → loss → backward → optimizer, batch after batch.

```python
model.fit(X_train_np, y_train_np, epochs=40, batch_size=16)
```

- `X_train_np` — rows of features (urgency, impact, n_words). Shape `(n_incidents, 3)`.
- `y_train_np` — the annotators’ 0/1 safety-signal labels. Same length `n_incidents`.
- `epochs=40` — walk through the **whole** training table 40 times.
- `batch_size=16` — each inner step uses 16 rows, not all `n` at once (mini-batch gradient descent).

After `fit`, the weights are no longer random. `predict` on a new row is the same layer arithmetic with those updated weights. No label required.

```text
    Sequential(...)   →  build the empty calculator (random weights)
    compile(...)      →  attach the grading rule and the update rule
                         (no data)
    fit(X, y)         →  actually grade guesses and change weights
    predict(X_new)    →  run the calculator only
```

Today Keras usually arrives **inside TensorFlow** (`tensorflow.keras`). **Keras 3** can also use PyTorch or JAX as the engine. Beginners should start with `tensorflow.keras` unless a tutorial says otherwise.

**Plain English:** scikit-learn’s `LogisticRegression` is one finished model. Keras is a box of Lego: an input, a hidden layer with [ReLU](#activation-functions), an output with [sigmoid](#softmax) or [softmax](#softmax). Same `fit` / `predict` feeling, but you choose [width and depth](#shallow-vs-wide-vs-deep-networks).

Reuse the 80-incident arrays from [scikit-learn](#scikit-learn) (or rebuild them from `read_excel`). Convert to NumPy:

```python
X_train_np = X_train.to_numpy()
X_test_np = X_test.to_numpy()
y_train_np = y_train.to_numpy()
y_test_np = y_test.to_numpy()
```

**A tiny binary classifier** (3 features → hidden 8 → 1 probability of a safety signal):

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(3,)),                 # urgency, impact, n_words
    layers.Dense(8, activation="relu"),       # hidden
    layers.Dense(1, activation="sigmoid"),    # P(safety signal)
])

model.compile(
    optimizer="adam",                         # cousin of [gradient descent](#gradient-descent)
    loss="binary_crossentropy",               # [log loss](#loss-functions)
    metrics=["accuracy"],
)

model.summary()
```

```text
    Dense(8)   :  3 inputs × 8 units + 8 biases  =  32 weights
    Dense(1)   :  8 inputs × 1 unit  + 1 bias    =   9 weights
```

That first layer is tiny because there are only 3 inputs. Vectorized ticket text can have 10,000+ features; a `Dense(128)` on that input learns more than a million parameters. See [counting trainable parameters](#counting-trainable-parameters).

**Train and evaluate**

```python
history = model.fit(
    X_train_np,
    y_train_np,
    epochs=40,
    batch_size=16,
    validation_split=0.2,    # hold out 20% of *train* as val
    verbose=0,
)

test_loss, test_acc = model.evaluate(X_test_np, y_test_np, verbose=0)
print("test accuracy", test_acc)

# plot the curves (needs matplotlib)
import matplotlib.pyplot as plt
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="val")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show()
```

`validation_split=0.2` is the [validation](#overfitting-and-generalization) slice. Watch `val_loss`; if it rises, stop or simplify.

**Predict**

```python
p = model.predict(X_test_np[:5], verbose=0)
print(p.ravel())                 # probabilities
print((p.ravel() >= 0.5).astype(int))   # labels
```

**Multiclass — signal type** (the second annotator column). Map the strings to integers first, then use [softmax](#softmax) and sparse categorical cross entropy:

```python
# 0=none, 1=med_error, 2=allergy_conflict, 3=missing_info
# y_type_train is those integers; X still has shape (n, 3)
multi = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(4, activation="softmax"),
])
multi.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
```

### Why it matters in ML

- Fastest honest path from “I understand layers” to a trained net.  
- `compile` is where you pick the [loss](#loss-functions) and optimizer — the same choices as the foundations pages.  
- Production and research often *start* in Keras, then drop into raw TensorFlow or PyTorch when you need a custom loop.  
- How Keras sits next to pandas / sklearn / PyTorch: [Deep Learning Libraries](#deep-learning-libraries). How many layers to stack: [shallow vs wide vs deep](#shallow-vs-wide-vs-deep-networks).

### Easy example

Logistic regression **as a one-layer net** (no hidden layer):

```python
logit = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(1, activation="sigmoid"),
])
logit.compile(optimizer="adam", loss="binary_crossentropy")
# logit.fit(X_train_np, y_train_np)  — same API; fewer weights than the 8-unit network
```

That *is* [logistic regression](#logistic-regression), written in Keras: “would an annotator mark this incident as a safety signal?” The hidden-layer version above is a [shallow net](#shallow-vs-wide-vs-deep-networks) — the first step into [deep learning](#activation-functions).

---

## TensorFlow

[← Back to Contents](#contents)

### What it is

**TensorFlow** (Google) is a full deep-learning **platform**: tensors, automatic gradients, GPU/TPU execution, saved models, TF Lite (phones), TF Serving (servers). **Keras is the front door.** Most beginners write Keras and never call lower-level TensorFlow until they need it.

A **tensor** is a NumPy-like array that TensorFlow can differentiate.

```python
import tensorflow as tf

t = tf.constant([[1.0, 1.0, 22.0], [3.0, 3.0, 8.0]])  # urgency, impact, n_words
print(t.shape)      # (2, 3)
print(t.numpy())    # back to NumPy when you need to print / plot
```

**Automatic differentiation** — the engine behind [gradient descent](#gradient-descent). Same toy as the NumPy / foundations pages (*x = 2*, *y = 10*, *w = 1*, *α = 0.1*):

```python
x = tf.constant(2.0)
w = tf.Variable(1.0)
alpha = 0.1

for step in range(3):
    with tf.GradientTape() as tape:
        y_hat = w * x
        loss = (y_hat - 10.0) ** 2
    grad = tape.gradient(loss, w)
    w.assign_sub(alpha * grad)
    print(step, "w =", float(w), "loss =", float(loss))
```

`GradientTape` **records** what happened to `w` so `tape.gradient(loss, w)` can return *dL/dw*. Keras `fit` is this loop, for every weight, every batch.

**When you leave Keras** (skimmable): custom training steps, `tf.data` pipelines for huge files, exporting a `SavedModel` for serving.

```python
# Conceptual — not required for the toy:
#   model.save("safety_signal.keras")
#   loaded = keras.models.load_model("safety_signal.keras")
```

### Why it matters in ML

- Default stack in many **production** Google-cloud / TF Serving shops.  
- `tf.keras` is how you should write TensorFlow in 2.x.  
- GradientTape is the “show your work” version of what [Keras](#keras) hides.  
- Next to pandas / sklearn / PyTorch: [Deep Learning Libraries](#deep-learning-libraries).

### Easy example

One [softmax](#softmax) over three logits, in TensorFlow:

```python
logits = tf.constant([1.0, 2.0, 0.0])
probs = tf.nn.softmax(logits)
print(probs.numpy())   # ≈ [0.245, 0.665, 0.090]
```

Same arithmetic as the softmax page.

---

## Which Library When

[← Back to Contents](#contents)

### What it is

You do not need every library on day one. Pick from the **job**, then grow.

| You are doing… | Start with | Why |
| --- | --- | --- |
| Load / clean a ServiceNow Excel export | **pandas** (`read_excel`) | Named columns, missing values, group-by |
| Means, distances, toy GD, matrices | **NumPy** | The numeric substrate |
| See a scatter or loss curve | **matplotlib** | Fast pictures |
| Tabular classify / regress / cluster, baselines | **scikit-learn** | One `.fit` API, pipelines, metrics |
| First neural net, course homework | **Keras** | Least boilerplate |
| Ship a TF graph, TF Lite, TF Serving | **TensorFlow** (+ Keras) | Platform around the net |
| Papers, Hugging Face, custom loops | **PyTorch** | Ecosystem + control |
| Gradient-boosted trees on tables | **[XGBoost](#xgboost)** or **[LightGBM](#lightgbm)** | Often beats a small net on spreadsheets |
| Rare-class tabular training | **[SMOTE](#smote)** (`imbalanced-learn`) | Synthesize minority rows on **train** only |
| Embed notes / queries for RAG | **[BGE-M3](#flagembedding-and-bge-m3)** (FlagEmbedding) or another retrieval-tuned model | See [Text Embeddings](#text-embeddings) for methods, libraries, and what is in favor |
| Pretrained BERT / GPT-style models | **Hugging Face** + PyTorch (or TF) | You load weights; you rarely train from scratch |

```text
    Data wrangling     →  pandas  (+ NumPy)
    Classical ML       →  scikit-learn
    Small / medium net →  Keras   (TF or PyTorch backend)
    Custom / research  →  PyTorch  (or TF GradientTape)
    Language models    →  Hugging Face on top of one of the above
```

**Keras vs TensorFlow vs PyTorch (the usual confusion):**

- **Keras** is the *language* of layers (`Sequential`, `Dense`, `compile`, `fit`).  
- **TensorFlow** is an *engine* that can run that language (and more).  
- **PyTorch** is a *different engine* with its own language (`nn.Module`, a manual loop).  
- They all do tensors + autodiff + GPU. Switching later is normal; the [foundations](#mathematical-foundations) do not change.

**A linear path for this notes doc**

```text
    1. pandas:     read_excel(ServiceNow export); keep annotator columns
    2. sklearn:    LogisticRegression baseline + train/test + metrics
    3. Keras:      same X, y through a small Sequential (safety signal)
    4. PyTorch:    rewrite that network once so the training loop is visible
    5. TensorFlow: GradientTape on the w·x toy if you want the TF spelling
```

If a stack trace mentions `numpy`, `DataFrame`, `Pipeline`, `keras`, `tf.`, or `torch.`, you now know which page to reopen.

### Why it matters in ML

- Job posts and papers name these tools; the algorithms in later sections are what they *implement*.  
- Using sklearn as a baseline before a net is how you know the net is worth the complexity.  
- Mixing them is normal: pandas → NumPy → sklearn **or** pandas → NumPy → PyTorch.

### Easy example

End-to-end sketch (pseudo-complete; glue to the pages above):

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# df = pd.read_excel("servicenow_incidents.xlsx")
df = pd.DataFrame({
    "urgency": urgency,
    "impact": impact,
    "n_words": n_words,
    "is_safety_signal": is_safety_signal,
})
X_train, X_test, y_train, y_test = train_test_split(
    df[["urgency", "impact", "n_words"]],
    df["is_safety_signal"],
    test_size=0.25,
    random_state=0,
    stratify=df["is_safety_signal"],
)

baseline = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())])
baseline.fit(X_train, y_train)
print("sklearn F1", f1_score(y_test, baseline.predict(X_test)))

# Then the Keras neural network: same X_train.to_numpy() into Sequential or SafetySignalNet.
```

That is the whole beginner stack in one cell: annotated Excel → split → scale → model → [F1](#f1-score).

---

## Cross Entropy

[← Back to Contents](#contents)

### What it is

**Cross entropy** measures how surprised you are when the **true** answer distribution is *p*, but you believed distribution *q* instead.

- [Entropy](#entropy) *H(p)* = mystery inside *p* alone.  
- **Cross entropy** *H(p, q)* = mystery of using *q* as your codebook / guesses for data that actually follow *p*.

If *q* matches *p*, cross entropy is as small as it can be (equal to *H(p)*). If *q* is wrong, cross entropy is **larger** — you are more surprised than you need to be.

**Practical example 1 — weather app:** Tomorrow is actually rainy (*p* puts nearly all mass on rain). Your app predicted 10% rain (*q*). You will be very surprised when it pours — **high cross entropy**. An app that predicted 90% rain is much less surprised — **lower cross entropy**.

**Practical example 2 — spam filter:** The email is spam. Model A says *P*(spam) = 0.95 → small loss. Model B says *P*(spam) = 0.05 → huge loss. Training **minimizes cross entropy** so confident wrong answers get punished hard.

For discrete outcomes:

```text
    H(p, q)  =  − Σ  p(x)  log q(x)
```

- **p(x)** — true probability of outcome *x* (in classification, often a **one-hot** label: 1 on the correct class, 0 elsewhere)  
- **q(x)** — model’s predicted probability of *x*  
- **log** — in information theory often log₂ (bits); in ML losses usually **ln** (natural log). Same idea either way  
- **Σ** — sum over classes / outcomes  

**Binary classification** (labels *y* ∈ {0,1}, model probability *ŷ* = *q*(class=1)):

```text
    L  =  − [ y · log ŷ  +  (1 − y) · log(1 − ŷ) ]
```

That single-example loss is often called **log loss** or **binary cross entropy**. Average it over the dataset to get the training loss.

| Situation | Cross entropy |
| --- | --- |
| *q* close to *p* (or *ŷ* close to true *y*) | **Low** — model not surprised |
| *q* far from *p* (confident but wrong) | **High** — model very surprised |
| Perfect match (*q* = *p*) | Equals entropy *H(p)* — best possible |

**Link to entropy:** Cross entropy = entropy of *p* + **KL divergence** *D_KL(p ∥ q)* (extra surprise from using the wrong distribution). You do not need KL to use CE as a loss; it explains why CE ≥ *H(p)*.

```text
    D_KL(p ∥ q)  =  H(p, q) − H(p)
                 =  Σ  p(x)  log( p(x) / q(x) )
```

If *q* = *p*, KL is **0** — no extra surprise. KL is **not symmetric**: *D_KL(p ∥ q)* is not *D_KL(q ∥ p)*. Training a classifier with one-hot *p* and predicted *q* shrinks this extra surprise (equivalently: it lowers cross entropy).

### Why it matters in ML

- Default training loss for **logistic regression**, **[softmax](#softmax) classifiers**, and many **neural nets** (including language models’ next-token loss).  
- Softmax + cross entropy gives well-behaved gradients when probabilities are wrong. See [loss functions](#loss-functions) for how this sits next to mean squared error.  
- Prefer reporting **probabilities** carefully: overconfident wrong *ŷ* → very large loss.  
- Related: [Perplexity](#perplexity) is basically exp(average cross entropy) for language models.

### Easy example

True label: **spam** (*y* = 1). Two models output *P*(spam):

| Model | *ŷ* = *P*(spam) | Binary CE *L* = −log *ŷ* | Plain words |
| --- | ---: | ---: | --- |
| A | 0.90 | −ln(0.90) ≈ **0.105** | Pretty sure spam — small loss |
| B | 0.20 | −ln(0.20) ≈ **1.609** | Thought “probably not spam” — large loss |

```text
    y = 1  →  L = − log ŷ          (the (1−y) term drops out)

    Model A:  L = − ln(0.90) ≈ 0.105
    Model B:  L = − ln(0.20) ≈ 1.609
```

If the true label were **not spam** (*y* = 0), the loss would be −log(1 − *ŷ*) instead — punishing high spam scores.

**Pattern:** cross entropy asks “how shocked is the model by the real label?” Training nudges *q* toward *p* by lowering that shock — usually with [gradient descent](#gradient-descent).

---

## Loss Functions

[← Back to Contents](#contents)

### What it is

A **loss** (also **cost** or **objective**, up to a sign) is a number for “how wrong is this model **right now** on this data?” Training tries to make it **small**. [Gradient descent](#gradient-descent) is the usual way to do that.

Different tasks use different losses. Two you will see constantly:

**Mean squared error (MSE)** — for **numbers** (regression). Same formula is also an [evaluation metric](#mean-squared-error-mse):

```text
    MSE  =  (1 / n)  Σ  (ŷᵢ − yᵢ)²
```

- **yᵢ** — true value  
- **ŷᵢ** — model’s prediction  
- Squaring: misses of +3 and −3 count the same; a miss of 4 hurts **more than twice** a miss of 2  

**Mean absolute error (MAE)** uses |ŷ − y| instead of a square — less obsessed with outliers.

**Log loss / cross entropy** — for **classes** (classification). For one example with true label *y* ∈ {0,1} and predicted probability *ŷ*:

```text
    L  =  − [ y · log ŷ  +  (1 − y) · log(1 − ŷ) ]
```

That is the [binary cross entropy](#cross-entropy) already defined. Confident-and-wrong is punished hard.

```text
    Same tiny model as the gradient-descent page:  ŷ = w · x
    One point:  x = 2,  y = 10,  w = 1  →  ŷ = 2

    squared error  =  (2 − 10)²  =  64     ← MSE on one row
```

That **64** is the loss GD will try to shrink.

| Predict… | Usual loss | Why |
| --- | --- | --- |
| A number (price, lab value) | **MSE** (or MAE) | Distance from the true number |
| A class (spam / not, diagnosis) | **Cross entropy** / log loss | Distance from the true *probability* |
| Next token in a language model | **Cross entropy** | Same idea, over the vocabulary |

**Maximum likelihood, again:** for classification, minimizing cross entropy **is** maximizing the [likelihood](#probability-and-bayes-theorem) of the true labels. For Gaussian noise around a numeric target, minimizing MSE is the same idea.

### Why it matters in ML

- You cannot run gradient descent until you have picked a loss.  
- The loss must match the output: MSE on raw class IDs is a common mistake; use CE after [softmax](#softmax) or a sigmoid.  
- Changing the loss changes *what* “better” means (outlier-sensitive vs not; class-weighted vs not).  
- [Regularization](#overfitting-and-generalization) is usually **loss + a penalty** on large weights.

### Easy example

House listed at **$300k**. Model A predicts $310k; model B predicts $200k.

```text
    MSE_A  =  (310k − 300k)²  =  100 million
    MSE_B  =  (200k − 300k)²  =    10 billion
```

B is much worse — squared error blows up large misses. For a **spam / not spam** label, switch to log loss: saying *P*(spam) = 0.01 when it *is* spam is a huge CE, even though “0.01 vs 1” looks like a small numeric gap if you naively squared it.

---

## Gradient Descent

[← Back to Contents](#contents)

### What it is

**Gradient descent** is the standard way ML models **learn**: repeatedly tweak parameters a little to make a **[loss](#loss-functions)** smaller. **Loss** is a score for “how wrong the model is right now” on the training data — bigger means worse predictions; training tries to drive it down.

Imagine the loss as a hilly landscape over parameter space. The **gradient** ∇*L* points uphill (steepest increase). Gradient descent steps **downhill** — that is exactly what this update does:

```text
    θ_new  =  θ_old  −  α · ∇L(θ_old)
```

Where each piece fits the hill story:

- **∇L(θ_old)** — which way is steepest **up** from where you stand  
- **− ∇L** — face the **opposite** way (downhill) — this **minus sign is the “descent”**  
- **α** — how big a step you take  
- **θ_old → θ_new** — move your parameters to a slightly lower spot on the loss hill  

So “gradient descent” is not a separate symbol in the formula; **the whole update rule *is* gradient descent**.

- **θ** — model parameters (weights, biases, …)  
- **θ_old** — those parameters **before** this update step (“where we are now”)  
- **θ_new** — the parameters **after** the update (“where we move to”)  
- **L(θ)** — loss at those parameters (e.g. [mean squared error](#loss-functions), [cross entropy](#cross-entropy))  
- **∇L(θ)** — gradient of the loss w.r.t. *θ* (vector of partial derivatives: how *L* changes if each parameter moves)  
- **α** — **learning rate** (step size). Too big → overshoot / diverge. Too small → crawls.

**Practical example 1 — thermostat with a twist:** You want room temperature *L* = (current − 72°)² as small as possible by turning a dial *θ*. If the room is too hot, the “gradient” says “turning the dial up makes error worse,” so you turn the dial **the other way** by a small step *α*.

**Practical example 2 — spam filter weights:** Loss = average cross entropy on emails. Gradient descent nudges each feature weight slightly so spam scores rise on real spam and fall on ham — thousands of tiny downhill steps.

**How to run it (one step)**

1. Pick starting parameters *θ* (often random / small).  
2. Compute loss *L* on data (full batch, mini-batch, or one example).  
3. Compute gradient ∇*L*.  
4. Update *θ ← θ − α ∇L*.  
5. Repeat until loss flattens or you hit a step limit.

| Variant | What gradient is computed on | Common name |
| --- | --- | --- |
| All training examples each step | Full dataset | **Batch** gradient descent |
| One example each step | Single row | **SGD** (stochastic) |
| Small random group each step | e.g. 32–256 rows | **Mini-batch** (default in deep learning) |

### Why it matters in ML

- Almost every neural net train loop is “forward → loss → backward (gradients) → optimizer step.”  
- Optimizers like **SGD + momentum**, **Adam**, **AdamW** are fancy cousins of the same downhill idea.  
- Learning rate (and schedule) is often the make-or-break hyperparameter.  
- Loss surfaces can have **local minima** / saddle points; in practice good init, overparameterization, and modern optimizers usually still find useful solutions.

### Easy example

Fit a tiny model: predict *y* with one weight: *ŷ = w · x*. Use squared error on **one** point (*x* = 2, *y* = 10). Start at *w* = 1, learning rate *α* = 0.1.

```text
    ŷ = w · x
    L = (ŷ − y)² = (w·2 − 10)²

    dL/dw = 2 · (2w − 10) · 2 = 8w − 40
```

| Step | *w* | *ŷ* = 2*w* | *L* = (*ŷ*−10)² | ∇*L* = 8*w*−40 | Update *w ← w − 0.1·∇L* |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0 | 2.0 | 64.0 | −32.0 | 1 − 0.1(−32) = **4.2** |
| 1 | 4.2 | 8.4 | 2.56 | −6.4 | 4.2 − 0.1(−6.4) = **4.84** |
| 2 | 4.84 | 9.68 | 0.102 | −1.28 | → **4.968** |

True best weight here is *w* = 5 (*ŷ* = 10). After a few downhill steps, *w* climbs from 1 toward 5 and loss collapses.

**Pattern:** compute how wrong you are → see which way parameters should move → take a small step that way → repeat.

The same *w · x* toy is written in [NumPy](#numpy), [TensorFlow](#tensorflow) (`GradientTape`), and [PyTorch](#pytorch) (`backward`) in the Python ML Stack.

---

## Softmax

[← Back to Contents](#contents)

### What it is

**Softmax** turns a list of raw scores (**logits**) into a [probability](#probability-and-bayes-theorem) distribution: each output is between 0 and 1, and they **sum to 1**.

```text
                    e^(zᵢ)
    softmax(zᵢ)  =  ─────────────
                    Σⱼ  e^(zⱼ)
```

- **zᵢ** — score for class *i* (can be any real number; negative is fine)  
- **e^(zᵢ)** — always positive, so the outputs are positive  
- **Σⱼ e^(zⱼ)** — total of those positives; dividing by it makes them sum to 1  

The largest logit gets the largest probability, but **every** class gets some share. [Multiclass](#multiclass-classification) logistic regression and most neural classifiers end with softmax, then [cross entropy](#cross-entropy).

A **sigmoid** is the two-class special case (spam vs not). Softmax is the same idea for three or more **mutually exclusive** classes ([multiclass](#multiclass-classification)). If several labels can be true at once, use [multi-label](#multi-label-classification) (one sigmoid per label) instead of softmax.

**Practical example — three animals:** The model’s last layer outputs scores `cat = 1.0`, `dog = 2.0`, `bird = 0.0`.

```text
    e^1.0 ≈ 2.718
    e^2.0 ≈ 7.389
    e^0.0 = 1.000
    sum   ≈ 11.107

    P(cat)  ≈ 2.718 / 11.107 ≈ 0.245
    P(dog)  ≈ 7.389 / 11.107 ≈ 0.665
    P(bird) ≈ 1.000 / 11.107 ≈ 0.090

    Predict:  dog          (argmax of the probabilities — same as argmax of the logits)
```

Raising every logit by the same amount does not change the probabilities (the *e^* terms all scale, then cancel). What matters is **how far apart** the scores are. Some systems divide logits by a **temperature** *T* before softmax: high *T* flattens the distribution (more uncertain); *T* → 0 makes it peaky (almost a hard winner).

### Why it matters in ML

- Pairs with [cross entropy](#cross-entropy): CE needs a predicted distribution *q*; softmax is how you get *q* from scores.  
- Output of [multiclass](#multiclass-classification) nets and many language-model next-token heads.  
- Compare [activation functions](#activation-functions): ReLU etc. are for *hidden* layers; softmax is almost always the *last* layer when you need class probabilities.

### Easy example

Two classes, scores `spam = 3`, `ham = 1`:

```text
    P(spam)  =  e^3 / (e^3 + e^1)  ≈  20.09 / 22.81  ≈  0.88
    P(ham)   =  e^1 / (e^3 + e^1)  ≈   2.72 / 22.81  ≈  0.12
```

The model is fairly sure spam. If the true label *is* spam, [log loss](#loss-functions) is −log(0.88) ≈ 0.13 (small). If the true label is ham, loss is −log(0.12) ≈ 2.12 (large) — and [gradient descent](#gradient-descent) will push the ham logit up / spam logit down.

---

## Deep Learning

[← Back to Contents](#contents)

Neural-net building blocks used inside language, image, and sequence models. Start with [how nets are shaped](#shallow-vs-wide-vs-deep-networks) (shallow / wide / deep), then [Activation Functions](#activation-functions); later pages assume both.

The **code** for those ideas is not a new set of libraries — it is the same stack as [The Python ML Stack](#the-python-ml-stack). [Deep Learning Libraries](#deep-learning-libraries) is the map of how pandas, scikit-learn, Keras, TensorFlow, and PyTorch show up in a net-training notebook.

---

## Shallow vs Wide vs Deep Networks

[← Back to Contents](#contents)

### What it is

A feedforward net has two size knobs:

| Knob | Meaning | What you type in [Keras](#keras) |
| --- | --- | --- |
| **Depth** | How many layers of computation, especially **hidden** layers | How many `Dense(...)` blocks you stack |
| **Width** | How many units sit in a layer | The `8` in `Dense(8, ...)` |

**Hidden** means “not the input and not the output.” [Logistic regression](#logistic-regression) is a net with **zero** hidden layers: one `Dense(1, activation="sigmoid")`. The tiny Keras example on this page is **one** hidden layer of 8 units. That is already a neural net; it is not “deep” yet.

```text
    Shallow + narrow              Shallow + wide
    x → [ 8 ] → y                 x → [ 256 ] → y

    Deep + narrow                 Deep + wide
    x → [16]→[16]→[16] → y        x → [256]→[256]→[256] → y
```

| Word | Working definition | Typical picture |
| --- | --- | --- |
| **Shallow** | 0–1 hidden layers (sometimes “a few”) | The [Keras](#keras) safety-signal net; a perceptron / [step](#step-functions) |
| **Wide** | Many units **in** a layer | `Dense(256)` instead of `Dense(8)` |
| **Deep** | Many hidden layers stacked | [CNNs](#convolutional-neural-networks) for images; Transformers for text |

People say “deep learning” for the *field* (see [Deep learning boom](#deep-learning-boom-2010s)). A **deep network** is the narrower claim: the *architecture* has many layers.

**Why depth is not automatic.** Without a nonlinear [activation](#activation-functions), stacked layers collapse to **one** linear map — extra depth does nothing. With ReLU / tanh / GELU, each layer can reshape the space, and a stack can build **features of features**.

**Universal approximation (plain version):** one hidden layer, **wide enough**, with a nonlinearity, can approximate almost any reasonable function. So you do not *need* depth in theory. In practice a **deep** net often learns the same job with **fewer weights**, because each layer reuses a simpler transformation. A [CNN](#convolutional-neural-networks) is the textbook case: early layers ≈ edges, later layers ≈ parts, then objects — that hierarchy *is* depth.

**Why width helps / hurts.** Extra units at the **same** layer look at the input in parallel (more patterns at one level of abstraction). A wide layer is often easier to train than an equally bulky deep stack: the [gradient](#gradient-descent) path is shorter. Cost: a `Dense` layer has about *(inputs × units) + units* weights, so width blows up memory and [overfit](#overfitting-and-generalization) risk on small tables.

**Why depth helps / hurts.** Depth is a bias toward **composition** (good for images, speech, language). Cost: gradients can **vanish** or explode as they travel backward through many layers — the reason hidden layers switched from [step](#step-functions) / saturated sigmoid to [ReLU](#activation-functions), and why [CNNs](#convolutional-neural-networks) grew **residual** (skip) connections. Capacity still scales with depth × width; more layers on 80 labeled rows is usually worse, not “more AI.”

Same parameter budget, two shapes:

```text
    Wide + shallow     one big mix of the raw inputs
    Narrow + deep      successive refinements of the last layer’s features
```

Neither wins always. On a **small table** (urgency, impact, word count), start [shallow](#keras) or even at [logistic regression](#logistic-regression). On **pixels**, a giant shallow `Dense` on every pixel is the wrong inductive bias — use a [CNN](#convolutional-neural-networks). On **text**, modern models are both wide *and* deep (and not plain `Dense` stacks — [Transformers](#generative-ai-and-agents-2017today)).

The first course notebook is shallow and narrow: 2 inputs → `Dense(4, tanh)` → `Dense(1, sigmoid)`. The [embeddings + net](#embeddings-plus-a-neural-network) sketch is still **shallow**, just **wider** (`Dense(64)` on a frozen vector).

### Why it matters in ML

- First architecture question after “do I even need a net?” Width and depth are how you spend [capacity](#overfitting-and-generalization).  
- “Deep learning” in the course title does not mean “add layers until it works.” On tabular tickets, a shallower model plus [regularization](#regularization) is often the better regularizer.  
- Trainability ([activations](#activation-functions), [gradient descent](#gradient-descent)) and **hierarchy** ([CNNs](#convolutional-neural-networks), [RNNs](#rnns)) are why depth became the default for perception and language — not because shallow nets are theoretically weak.  
- In code you pick both knobs every time you write `Sequential` — see [Keras](#keras) and [PyTorch](#pytorch).

### Easy example

Four nets on the same 3-feature safety-signal task. Count only trainable weights:

```text
    A. Logistic (0 hidden)     3×1 + 1           =    4
    B. Shallow, narrow         3×8+8 + 8×1+1     =   41     ← Keras page default
    C. Shallow, wide           3×64+64 + 64×1+1  =  257
    D. Deep, narrow            3×8+8 + 8×8+8 + 8×1+1 = 113
```

```python
from tensorflow import keras
from tensorflow.keras import layers

# A — logistic regression as a net
shallowest = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(1, activation="sigmoid"),
])

# B — one hidden layer, 8 units (shallow + narrow)
shallow_narrow = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

# C — still one hidden layer, more units (shallow + wide)
shallow_wide = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

# D — two hidden layers, 8 units each (deeper, still narrow)
deep_narrow = keras.Sequential([
    layers.Input(shape=(3,)),
    layers.Dense(8, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])
```

On ~80 labeled incidents, **A** or **B** is the honest first try. **C** and **D** fit the training sheet more easily and [overfit](#overfitting-and-generalization) unless you have more labels, [dropout](#regularization) / early stopping, and a frozen test set. Watch `val_loss` the same way the [Keras](#keras) page does.

| Situation | Bias toward |
| --- | --- |
| Few rows, few numeric columns | Shallow (or no hidden layer) |
| Frozen [embedding](#text-embeddings), modest labels | Shallow, moderate width — [this sketch](#embeddings-plus-a-neural-network) |
| Images / spectrograms | Deep, usually a [CNN](#convolutional-neural-networks) (not a wider `Dense`) |
| Sequences / language | Deep ([RNN](#rnns) historically; Transformer now) |
| Train loss high, val loss high | Underfit — try a bit more width **or** one more layer, then stop |
| Train loss tiny, val loss rising | Overfit — narrower, shallower, or more [regularization](#regularization) |

---

## Activation Functions

[← Back to Contents](#contents)

### What it is

An **activation function** is a nonlinear function applied to a neuron’s weighted sum so the network can learn **curves and combinations**, not just straight lines.

```text
    z  =  w · x + b          (linear score)
    a  =  f(z)               (activation)
```

- **z** — pre-activation (weighted sum + bias)  
- **f** — activation function  
- **a** — output passed to the next layer (or to the loss head)

Without nonlinearity, stacking layers still collapses to one big linear map — useless for most real tasks. That is why [depth](#shallow-vs-wide-vs-deep-networks) only counts once hidden layers have an activation.

| Activation | Formula (typical) | Notes | Commonly used for |
| --- | --- | --- | --- |
| **Sigmoid** | *σ(z) = 1 / (1 + e^(−z))* | Outputs ~(0, 1); classic for binary probs; can **saturate** (tiny gradients) | Binary classification (ex. spam / not spam) |
| **Tanh** | *tanh(z)* | Outputs ~(-1, 1); zero-centered; can still saturate | Classification, regression, and sequence problems (older RNNs); now mostly ReLU-family |
| **ReLU** | *max(0, z)* | Default in many CNNs/MLPs; fast; “dying ReLU” if many units stuck at 0 | Default **hidden** activation in many CNNs/MLPs |
| **Leaky ReLU / GELU / SiLU** | variants of ReLU-ish smooth/leaky forms | Common in modern nets and Transformers | **Hidden** layers; GELU/SiLU common in Transformers |
| **Softmax** | *e^(zᵢ) / Σ e^(zⱼ)* over classes | Turns a vector of scores into a **probability distribution** | **Output** for multi-class (one of *K* labels); not a hidden activation |

**Name note — Tanh:** **Tanh** means **hyperbolic tangent**. A **hyperbola** is a symmetrical open curve with two separate branches that approach straight-line asymptotes but never touch them. `tanh` is the hyperbolic analog of ordinary `tan`; in ML you mainly care that it maps any real *z* into roughly (−1, 1).

**Practical example:** A spam model’s last layer might use **sigmoid** (one spam probability). An ImageNet classifier’s last layer uses **Softmax** over 1000 class scores. Hidden layers often use **ReLU** or **GELU**.

### Why it matters in ML

- Choice of *f* affects **trainability** (vanishing gradients), **speed**, and **output type** (prob vs unbounded score).  
- Hidden-layer activations create the network’s representational power; output activations must match the [loss](#loss-functions) (sigmoid / [softmax](#softmax) + [CE](#cross-entropy) is the usual pair).  
- In code: `activation="relu"` in [Keras](#keras), `torch.relu` in [PyTorch](#pytorch).  
- See also [Step Functions](#step-functions) — a historical / conceptual ancestor of smooth activations.

### Easy example

```text
    z = 2.0

    Sigmoid(2) ≈ 0.88     →  “fairly sure” if used as a probability
    ReLU(2)    = 2.0      →  passes the positive signal through
    ReLU(−3)   = 0        →  shuts the unit off
```

---

## Step Functions

[← Back to Contents](#contents)

### What it is

A **step function** (often the **Heaviside** / unit step) outputs a hard on/off value from a threshold:

```text
    f(z)  =  1  if z ≥ 0
             0  if z < 0
```

(Sometimes −1 / +1 is used instead of 0 / 1 — same idea: a sharp jump.)

This is the activation in the classic **perceptron**: fire or don’t fire. It is **not** the usual choice inside modern deep nets trained with [gradient descent](#gradient-descent), because the flat regions have **gradient ≈ 0** almost everywhere (you get no useful “which way to nudge *w*” signal).

| Property | Step | Soft stand-ins (sigmoid / tanh) |
| --- | --- | --- |
| Output | Hard 0/1 (or ±1) | Smooth in (0,1) or (−1,1) |
| Gradient for training | Basically useless | Usable (until saturation) |
| Role today | Teaching / threshold logic | Rare as hidden activations |

**Practical example:** “If weighted evidence for ‘cat’ ≥ 0, predict cat; else not cat” — that *is* a step. Modern models replace the hard step with sigmoid/softmax so training can fine-tune weights continuously.

### Why it matters in ML

- Historical root of neural nets ([Early ideas](#early-ideas-1940s1950s), Perceptron).  
- Clarifies *why* we use smooth activations: **backprop needs slopes**.  
- Hard thresholds still show up *outside* the net (e.g. “predict class 1 if *p* ≥ 0.5”) — that’s a decision rule on top of a soft probability, not the hidden activation.

### Easy example

```text
    z:     −2   −0.1    0     0.1    3
    step:   0     0     1      1     1

    Same z through sigmoid ≈  0.12  0.48  0.50  0.52  0.95
    → soft “maybe” values instead of a cliff
```

---

## RNNs

[← Back to Contents](#contents)

### What it is

A **Recurrent Neural Network (RNN)** processes a **sequence** one step at a time and keeps a **hidden state** that remembers what came before.

```text
    h_t  =  f( W_h · h_(t−1)  +  W_x · x_t  +  b )
    y_t  =  g( W_y · h_t + c )     (optional output each step)
```

- **x_t** — input at time *t* (word embedding, frame, sensor sample, …)  
- **h_t** — hidden state after seeing steps 1…*t*  
- **f** — activation (often tanh); **LSTM/GRU** replace this with gated updates  
- Same weights **W** reused at every time step (**weight sharing** over time)

```text
    x_1 → h_1 → h_2 → h_3 → …
           ↑      ↑      ↑
          x_1    x_2    x_3
```

**Vanilla RNNs** struggle with long-range dependencies (**vanishing/exploding gradients**). **LSTMs** and **GRUs** add gates that learn what to keep, write, or forget — the workhorses of pre-Transformer sequence modeling.

**Practical example:** Read a sentence word by word; after “not …”, the hidden state should carry negation so the sentiment of “good” flips later in “not very good.”

### Why it matters in ML

- Natural fit for **text, speech, time series, event logs** before Transformers dominated NLP.  
- Still used in some streaming / small-footprint settings; ideas (state over time, gating) show up everywhere.  
- Today many NLP tasks prefer **Transformers** (see [Generative AI history](#generative-ai-and-agents-2017today)), but RNNs remain foundational vocabulary.

### Easy example

```text
    Sentiment over time:

    t=1  "not"   → h_1 stores negation
    t=2  "bad"   → h_2 combines negation + "bad" → negative sentiment
    t=3  "!"     → h_3 reinforces; output y = negative
```

---

## Convolutional Neural Networks

[← Back to Contents](#contents)

### What it is

A **Convolutional Neural Network (CNN)** is built for **grid-like data** (images, audio spectrograms, sometimes text) using **convolution filters** that scan locally and reuse the same weights everywhere.

```text
    Input image
        → Conv (filters detect edges/textures)
        → Activation (e.g. ReLU)
        → Pooling (downsample, keep salient signals)
        → … more conv blocks …
        → Dense / Softmax head  →  class probabilities
```

**Convolution idea:** a small kernel (e.g. 3×3) slides over the input; at each location it computes a weighted local sum → a **feature map**.

| CNN idea | Meaning |
| --- | --- |
| **Local receptive field** | Each unit sees a patch, not the whole image at once |
| **Weight sharing** | Same filter applied at every position |
| **Hierarchy** | Early layers ≈ edges; deeper ≈ parts/objects — this is [depth](#shallow-vs-wide-vs-deep-networks) doing work |
| **Pooling** | Shrink spatial size; add some translation robustness |

**Practical example:** [AlexNet / ImageNet (2012)](#deep-learning-boom-2010s) — CNNs on GPUs crushed image classification and kicked off the modern deep-learning boom. Phone photo apps still use CNN (or CNN+Transformer hybrid) backbones.

### Why it matters in ML

- Default classical architecture for **vision** (classification, detection, segmentation).  
- Far fewer parameters than a giant dense net on raw pixels, and respects spatial structure.  
- Design motifs (conv, residual connections, batch norm) influenced almost all later deep models.

### Easy example

```text
    8×8 grayscale patch of a handwritten "7"

    3×3 "vertical line" filter fires strongly on the stem
    3×3 "horizontal line" filter fires on the top bar
    Later layers combine those hits → "this looks like a 7"
    Softmax → high P(digit=7)
```

---

## GANs

[← Back to Contents](#contents)

### What it is

A **Generative Adversarial Network (GAN)** trains **two** networks against each other:

| Network | Job |
| --- | --- |
| **Generator (G)** | Turn random noise *z* into a fake sample *G(z)* (image, etc.) |
| **Discriminator (D)** | Tell **real** training examples from **fakes** |

```text
    Noise z  →  Generator  →  fake x̃
                              ↓
    Real x  →  Discriminator  →  “real or fake?”
```

Training is a **minimax game**: *G* tries to fool *D*; *D* tries to catch *G*. At equilibrium, fakes look like the data distribution and *D* cannot tell them apart (in theory).

**Practical example:** Generate realistic faces or the next frame of a video; classic demos (DCGAN, StyleGAN) made “AI art / deepfakes” mainstream long before diffusion models took the spotlight.

### Why it matters in ML

- Landmark **generative** approach (Goodfellow et al., 2014): learn to **sample** new data, not only classify.  
- Inspired image synthesis, data augmentation, and domain translation (CycleGAN, etc.).  
- Training can be **unstable** (mode collapse, oscillating loss); many teams now prefer **diffusion** or likelihood-based models for reliability — but GAN ideas remain important.
- Two prompted LLM “personas” arguing is **not** a GAN — see below.

### GAN vs two-persona LLM debate

A **two-persona LLM debate** (advocate vs critic, pro vs con, sometimes a third “judge”) is a common [multi-agent](#multi-agent-systems) prompt pattern. It *sounds* like a GAN: two sides oppose each other. It is a **metaphor**, not the same algorithm.

| | **Two-persona LLM debate** | **GAN** |
| --- | --- | --- |
| **What opposes** | Two **roles** in a prompt (often **one** frozen model, two system messages) | **Generator** vs **Discriminator** — two networks with their own weights |
| **When it happens** | At **inference**: generate the next tokens | During **training**: backprop updates *G* and *D* |
| **The signal** | Text (and maybe an LLM-as-judge score). No gradient into the model unless you later fine-tune | A **differentiable loss**. *D*’s “real vs fake” score is how *G* learns |
| **What “good” means** | A more persuasive, complete, or correct **argument** | Fake **samples** that match the **data distribution** (images, etc.) |
| **What each side sees** | The other side’s **words** | *G* never reads a critique; it gets **gradients** through *D*. *D* sees real *x* and fake *G(z)* |
| **Equilibrium** | A judge stops the thread, or someone yields — not a formal Nash point | In theory *D* is 50/50 and cannot tell real from fake |
| **Learns new weights?** | No, unless you separately train on the transcript | Yes — that *is* the method |

```text
    Debate (inference)                 GAN (training)

    Persona A  ←→  Persona B           Noise z → G → fake
         (same or two LLMs,                  ↓
          weights frozen)              D(real, fake) → loss
                                             ↓
                                       update G and D
```

**Why the mix-up happens:** both are “adversarial,” and both can improve an output by adding an opponent. A critic persona can catch a bad draft the way *D* catches a bad image.

**Why that analogy breaks:** a debate does not train a sampler of a dataset. The critic is not a classifier on *real vs generated training examples*. The generator is not a noise-to-sample network. If you freeze *G* and *D* and only chat as “Generator” and “Discriminator,” you have a skit, not a GAN.

Related but still not GANs: **AI safety via debate** (two models argue, a judge picks a winner), **Constitutional AI**-style critique-and-revise, and LLM-as-judge evals. Those are inference- or preference-training setups. They borrow the *idea* of opposition; they do not implement Goodfellow et al. (2014).

**If you want something GAN-like with language:** you would train a generator of text (or embeddings) against a discriminator that sees real corpus text vs generated text, and you would **update weights**. That is rare now; language generation is usually maximum-likelihood (GPT-style) or preference optimization, not a classic GAN game.

### Easy example

```text
    Dataset:  photos of shoes

    Early training:  G makes blurry blobs; D easily says "fake"
    Later:           G makes shoe-like images; D is often unsure
    Result:          sample z ~ Normal → G(z) → a new shoe image
                     that was never in the training set
```

---

## Deep Learning Libraries

[← Back to Contents](#contents)

### What it is

[CNNs](#convolutional-neural-networks), [RNNs](#rnns), and [shallow vs deep](#shallow-vs-wide-vs-deep-networks) are **ideas**. This page is the **keyboard** for those ideas. The full tutorials already live under [The Python ML Stack](#the-python-ml-stack) — do not relearn pandas here. Use this as the map of *when each library shows up in a deep-learning notebook*.

```text
    Excel / CSV / notes
           │
           ▼
    pandas          load, clean, named columns
           │
           ▼
    NumPy           the numeric grid the net actually multiplies
           │
           ▼
    scikit-learn    split, scale, baseline (logistic / SVM / tree)
           │
           ▼
    Keras  or  PyTorch   (TensorFlow is the usual Keras engine)
           │
           ▼
    matplotlib      loss curves, decision boundary, confusion picture
```

| Library | Job in a **deep-learning** notebook | Full page |
| --- | --- | --- |
| **[pandas](#pandas-and-dataframes)** | Read the table, keep annotator labels, drop leakage columns | Tables, `read_excel`, `X` / `y` |
| **[NumPy](#numpy)** | `to_numpy()` — Keras / PyTorch eat arrays, not DataFrames | Grids, broadcasting, toy GD |
| **[matplotlib](#matplotlib)** | Plot train vs val [loss](#loss-functions); draw the circles / boundary | Pictures |
| **[scikit-learn](#scikit-learn)** | `train_test_split`, [feature scaling](#feature-scaling), **baseline** before a net; `make_circles` in the first course notebook | `.fit` / `.predict`, pipelines, metrics |
| **[Keras](#keras)** | Stack `Dense` / conv / recurrent layers; `compile` + `fit` | Fastest first net |
| **[TensorFlow](#tensorflow)** | Engine under `tensorflow.keras`; `GradientTape` if you leave Keras | Tensors, save/serve, GPU |
| **[PyTorch](#pytorch)** | Same math, you write the training loop (`nn.Module`) | Research default, Hugging Face |
| **[Which Library When](#which-library-when)** | Pick one stack and grow | Decision table |

**scikit-learn is not a deep-learning framework.** It has `MLPClassifier` (a small multi-layer perceptron) for toy nets. For [CNNs](#convolutional-neural-networks), [RNNs](#rnns), GPUs, and anything you will actually ship as “deep,” use [Keras](#keras) or [PyTorch](#pytorch). sklearn still belongs in the *same notebook*: it owns the split, the scaler (fit on **train** only), the logistic / tree **baseline**, and often the [metrics](#classification-metrics).

**Keras vs TensorFlow vs PyTorch** (same three-line version as the stack page):

- **Keras** — the language of layers (`Sequential`, `Dense`, `fit`).  
- **TensorFlow** — an engine that runs that language.  
- **PyTorch** — a different engine (`nn.Module` + a loop you write).

They all do tensors + autodiff + GPU. The [foundations](#mathematical-foundations) do not change. Decision table: [Which Library When](#which-library-when).

**Related tools that are not this page’s job**

| Tool | When it appears next to a net | See |
| --- | --- | --- |
| **[SMOTE](#smote)** | Rare-class **train** rows, before `to_numpy()` | Still train-only; not a layer |
| **[XGBoost](#xgboost) / [LightGBM](#lightgbm)** | Often *beats* a small net on a spreadsheet | Try before adding hidden layers |
| **Hugging Face Transformers** | Load a pretrained language model on top of PyTorch (or TF) | [Generative AI](#generative-ai-and-agents-2017today), [Text Embeddings](#text-embeddings) |
| **[FlagEmbedding / BGE-M3](#flagembedding-and-bge-m3)** | Frozen vectors → then a [shallow](#shallow-vs-wide-vs-deep-networks) Keras head | [Embeddings + neural network](#embeddings-plus-a-neural-network) |

### Why it matters in ML

- A “deep learning section” that never names pandas or sklearn hides how real notebooks start. The net is the last box.  
- Mixing jobs is the usual mess: scaling in Keras *and* sklearn, fitting the scaler on test, or skipping a logistic baseline.  
- The first course notebook is this pipeline in miniature: [sklearn](#scikit-learn) `make_circles` → [Keras](#keras) `Sequential` → [matplotlib](#matplotlib) contour.  
- When you add [width or depth](#shallow-vs-wide-vs-deep-networks), you still use the same four libraries; only the `Sequential` / `nn.Module` changes.

### Easy example

Same safety-signal table, two models, one split (sketch — details on the linked pages):

```python
# pandas: load and slice — see that page
# X, y = ...

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y
)
scaler = StandardScaler().fit(X_train)          # train only
X_train_np = scaler.transform(X_train)
X_test_np = scaler.transform(X_test)

baseline = LogisticRegression().fit(X_train_np, y_train)
print("sklearn F1", f1_score(y_test, baseline.predict(X_test_np)))

from tensorflow import keras
from tensorflow.keras import layers

net = keras.Sequential([
    layers.Input(shape=(X_train_np.shape[1],)),
    layers.Dense(8, activation="relu"),         # shallow net — see that page
    layers.Dense(1, activation="sigmoid"),
])
net.compile(optimizer="adam", loss="binary_crossentropy")
net.fit(X_train_np, y_train, epochs=40, verbose=0)
# matplotlib: plot net.history if you used a History callback — see [matplotlib](#matplotlib)
```

Rewrite `net` as `SafetySignalNet` on the [PyTorch](#pytorch) page when you want the training loop visible. Do not start a second split.

---

## Overfitting and Generalization

[← Back to Contents](#contents)

### What it is

A model **generalizes** if it does well on **new** examples, not just the ones it trained on. **Overfitting** is the failure mode: the model memorizes the training set (noise, typos, one-off patients) and then stumbles in the wild.

**Underfitting** is the opposite: the model is too crude to capture the real pattern (even training performance is poor).

```text
    Underfit     →  high train error, high test error     (too simple)
    Overfit      →  low  train error, high test error     (too memorizing)
    Just right   →  low-ish train error, similar test error
```

**Plain English:** A student who memorizes last year’s answer key scores 100% on that packet and fails a new exam. A student who skipped class fails both. The goal is the student who learned the *pattern*.

**Train / validation / test** serve different jobs:

```text
    Training set    →  learn the model’s weights and biases
    Validation set  →  compare models, tune hyperparameters, pick a
                       probability threshold, decide when to stop
    Test set        →  untouched until development is done; final
                       unbiased evaluation
```

A common split is roughly 70 / 15 / 15, or 80 / 10 / 10, as long as the **test** set stays frozen — the same discipline as a held-out annotation set. If data are scarce, **k-fold cross-validation** rotates which slice is the val set and averages.

With a small, **[imbalanced](#class-imbalance)** dataset, use **stratified** splitting or stratified cross-validation so each slice keeps a similar share of positive and negative tickets. A lucky random split can put almost all the rare safety signals in train and none in test — then every metric lies.

Assume new rows are drawn like the old ones (**i.i.d.**). If production notes look different from the training hospital, test scores will lie — that is a **distribution shift**, not just overfitting.

**Two reasons the ticket classifier overfits easily**

1. **Class imbalance.** About 90–95% of tickets may be negative (not a patient-safety signal). A net can look accurate by predicting “negative” almost always. See [class imbalance](#class-imbalance).
2. **Model capacity.** Vectorized ticket text can create a very large number of input features, while expert-labeled rows are few. A network with many trainable parameters may memorize those records instead of learning patterns that generalize.

**Bias–variance (plain version):**

- **Bias:** error from a model too simple to represent the truth (underfitting).  
- **Variance:** error from a model that wiggles too much with whichever sample it saw (overfitting).  
You want both small; making the model more flexible usually cuts bias and raises variance.

### Counting trainable parameters

In [Keras](#keras), print the architecture with:

```python
model.summary()
```

The line that matters is **Trainable params** — the weights and biases learned from the labeled tickets.

For a `Dense` layer:

```text
    Parameters  =  (number of inputs × number of neurons) + number of neurons
```

The last term is one **bias** per neuron. Example: a layer that receives 10,000 vectorized-text features and contains 128 neurons learns:

```text
    (10,000 × 128) + 128  =  1,280,128
```

That first layer alone has more than 1.28 million trainable parameters. A high parameter count relative to the number and diversity of labeled examples increases the model’s capacity to memorize the training data. There is **no** universal rule that you need more records than parameters. The strongest practical evidence of overfitting is a large performance gap between training data and unseen validation or test data.

Overfitting may be occurring when training loss keeps falling while validation loss rises, or when training metrics are substantially better than validation and test metrics.

### Regularization

**Regularization** is a deliberate handicap so the model prefers **simpler** explanations.

| Idea | What you do |
| --- | --- |
| **L2** (weight decay) | Add λ Σ *w*² to the [loss](#loss-functions) — large weights cost extra |
| **L1** | Add λ Σ \|*w*\| — can drive some weights to **0** ([feature selection](#feature-selection)) |
| **Early stopping** | Stop [gradient descent](#gradient-descent) when **val** loss bottoms out, not train loss |
| **Dropout** | In neural nets, randomly drop units during training so no single path can memorize |
| **More data / simpler model** | Often the best regularizer: more examples, or a shallower tree / [shallower or narrower net](#shallow-vs-wide-vs-deep-networks) |

The λ (or an SVM’s *C*, which is a cousin) is a hyperparameter — tune it on **validation**, not test. In sklearn **logistic regression**, the knob is `C` and it is **upside down**: small `C` = strong penalty. [Decision trees](#decision-tree-classification) that overfit are often regularized by **max depth**, **min samples per leaf**, or by switching to a [forest](#random-forest-classification).

**Practical text example:** [TF–IDF](#tf-idf) → `LogisticRegression(C=1.0)`. IDF and regularization are different jobs (see that page). On a few hundred tickets, start with `TfidfVectorizer(ngram_range=(1, 2), min_df=2)` and try `C` in `{0.1, 1, 10}` on validation.

### Why it matters in ML

- Train [accuracy](#accuracy) is not the goal; **test** (or production) performance is.  
- Almost every “this model is great in the notebook and terrible live” story is overfitting, leakage, or shift.  
- Safety classifiers on rare events overfit especially easily — few positives, many ways to memorize them. Duplicating those positives makes it worse; [SMOTE](#smote) interpolates instead, and still must stay **train-only**.  
- Report training, validation, and test [PR AUC](#pr-auc) / [ROC AUC](#roc-auc) **separately**. A huge train–test gap is the evidence of overfitting; a large trainable-parameter count is only a risk factor.

### Easy example

Twenty patients, a deep tree, vs a short rule:

```text
                    Train accuracy    Held-out accuracy
    Deep tree            100%                 62%     ← overfit
    “if rash after drug
     and drug still active
     → flag”              84%                 81%     ← generalizes
```

The tree found quirks of those twenty charts. The short rule captures a pattern that still holds on new charts. Regularization, a validation set, and a frozen test set are how you tell the difference **before** you ship.

**Same idea on the ticket DNN.** Suppose the network produces:

```text
                    ROC AUC     PR AUC
    Training          0.99        0.96
    Validation        0.78        0.19
    Test              0.76        0.16
```

The model has learned the training records extremely well and does not generalize nearly as well to new tickets. That gap is strong evidence of overfitting — stronger than counting parameters by itself.

---

## Evaluation Metrics

[← Back to Contents](#contents)

Classic scores for **classification** (and related prediction tasks), built from the confusion-matrix counts. For **numbers** (regression), use [MSE](#mean-squared-error-mse) / RMSE / MAE and [R-squared](#r-squared) — not [accuracy](#accuracy).

```text
                    Predicted Positive    Predicted Negative
    Actual Positive      TP                    FN
    Actual Negative      FP                    TN
```

On the patient-safety ticket classifier, **positive** means “this ticket is a patient-safety signal.” If positives are rare, do not lead with [accuracy](#accuracy). Use [precision](#precision), [recall](#recall), [F1](#f1-score) / [F2](#f2-score) at a chosen [threshold](#precisionrecall-tradeoff), plus [PR AUC](#pr-auc) as the primary threshold-independent metric and [ROC AUC](#roc-auc) as a secondary ranking metric. See [class imbalance](#class-imbalance) and [evaluating the Keras classifier](#evaluating-the-keras-classifier).

---

## Accuracy

[← Back to Contents](#contents)

### What it is

**Accuracy** is the fraction of predictions that are correct.

```text
    Accuracy  =  (TP + TN) / (TP + TN + FP + FN)
```

**In practical terms:** out of everything the model scored, what share did it get **right** — both the “yes” calls that were truly yes (**TP**) and the “no” calls that were truly no (**TN**)? The denominator is simply **all** predictions (right or wrong).

**Example 1 — email spam filter**

```text
    100 emails:  40 spam, 60 not spam
    Model results:  TP=35,  FN=5,  TN=55,  FP=5

    Accuracy  =  (35 + 55) / 100  =  0.90
    →  90% of emails were labeled correctly (spam or not).
```

**Example 2 — medical test (disease vs healthy)**

```text
    200 patients:  20 sick, 180 healthy
    Test results:  TP=18,  FN=2,  TN=170,  FP=10

    Accuracy  =  (18 + 170) / 200  =  0.94
    →  94% of patients got the right call — but see the caveat below:
        missing 2 sick people still matters more than the headline %.
```

**Example 3 — digit classifier (0–9, “correct class” counts)**

```text
    1,000 handwritten digits
    Correct predictions:  970
    Wrong predictions:     30

    Accuracy  =  970 / 1000  =  0.97
    →  Same idea without spelling out TP/TN: share of labels that match the truth.
```

### Caveat

Misleading on **[imbalanced](#class-imbalance)** data. If 90–95% of hospital IT tickets are *not* patient-safety signals, always predicting “not a signal” is 90–95% accurate and detects **zero** safety events. Prefer [precision](#precision) / [recall](#recall) / [F1](#f1-score) / [F2](#f2-score) on the rare class, and [PR AUC](#pr-auc) as the headline ranking metric. If the *training* counts are the problem, see [SMOTE](#smote).

**Worked ticket example.** 1,000 tickets:

```text
    50  actual patient-safety signals
    950 actual negatives

    Classifier:  TP=40  FN=10  FP=90  TN=860

    Accuracy  =  (40 + 860) / 1000  =  0.90
```

90% accuracy is *lower* than the 95% a useless all-negative classifier would get. The real classifier is still useful: it finds 40 of the 50 safety signals. Accuracy hid that. Full walk-through: [class imbalance](#class-imbalance).

---

## Class Imbalance

[← Back to Contents](#contents)

### What it is

**Class imbalance** means one label is much more common than the other. On hospital IT tickets, about **90–95%** may be negative: they are not patient-safety signals.

If only 5% of tickets are positive, a classifier that predicts **every** ticket as negative obtains **95% [accuracy](#accuracy)** and detects **no** safety signals. Accuracy is therefore misleading and should not be the primary metric.

**Worked example — 1,000 tickets**

```text
    50  actual patient-safety signals
    950 actual negatives

    The classifier:
        correctly detects 40 signals          TP = 40
        misses 10 signals                     FN = 10
        incorrectly flags 90 negative tickets FP = 90
        correctly rejects 860 negatives       TN = 860
```

```text
                    Predicted Positive    Predicted Negative
    Actual Positive      40                     10
    Actual Negative      90                    860
```

```text
    Accuracy   =  (40 + 860) / 1000  =  90%
    Precision  =  40 / (40 + 90)     =  30.8%     [precision](#precision)
    Recall     =  40 / (40 + 10)     =  80%       [recall](#recall)
    F1         ≈  44.5%                           [F1](#f1-score)
    F2         ≈  60.6%                           [F2](#f2-score)
```

90% accuracy is worse than the 95% of the all-negative dummy. The real classifier is still the useful one: it finds 40 of 50 signals. That is why you lead with precision, recall, F-scores, and [PR AUC](#pr-auc), not accuracy.

**Training implication.** Imbalance is also an [overfitting](#overfitting-and-generalization) risk: the net can memorize the few positives. Use stratified train / val / test splits so each slice keeps a similar positive rate. [SMOTE](#smote) (train only) or class weights can help the *optimizer*; they do not make accuracy a good headline.

### Why it matters in ML

- Rare events are the default in fraud, disease screening, and patient-safety queues.  
- A 95% accurate model can be a model that never fires.  
- [ROC AUC](#roc-auc) can look strong on the same data because the false-positive rate divides by the huge negative count; [PR AUC](#pr-auc) makes the false-alert burden visible.

### Easy example

Same 1,000 tickets, two “models”:

```text
                    Accuracy   Recall on signals   Alerts sent
    Always “No”        95%            0%               0
    Real classifier    90%           80%             130
```

Only the second one is a detector. Translate it for stakeholders: it identifies 40 of every 50 signals, misses 10, and sends reviewers 130 tickets, of which 40 are genuine.

---

## Precision

[← Back to Contents](#contents)

### What it is

**Precision** (positive-class precision) asks: of all tickets classified as patient-safety signals, what proportion really are patient-safety signals?

**Mnemonic:** Precision — of all **P**ositive results, how many of the **P**ositives are real.

```text
    Precision  =  TP / (TP + FP)
```

High precision → few false alarms. Low precision creates extra expert-review workload.

### Easy example

```text
    Spam filter flags 10 emails; 8 are truly spam
    →  Precision = 8/10 = 0.80
```

**Patient-safety tickets** (same counts as [class imbalance](#class-imbalance)):

```text
    TP = 40    FP = 90

    Precision  =  40 / (40 + 90)  =  40 / 130  =  30.8%
```

The classifier generates **130 alerts**, but only 40 are genuine. About three out of every ten alerts are correct. That is operationally important: reviewers spend most of their time on false alarms.

---

## Recall

[← Back to Contents](#contents)

### What it is

**Recall** (also called **sensitivity** or the **true-positive rate**) asks: of all genuine patient-safety signals, what proportion did the classifier detect?

```text
    Recall  =  TP / (TP + FN)
```

High recall → few misses. Recall is especially important when failing to identify a patient-safety signal is costly.

### Easy example

```text
    20 real spam emails; filter catches 16
    →  Recall = 16/20 = 0.80
```

**Patient-safety tickets:**

```text
    TP = 40    FN = 10

    Recall  =  40 / (40 + 10)  =  80%
```

The classifier detects 80% of the genuine signals and misses 20%.

[Precision](#precision) and recall measure different things:

- **Precision** — how trustworthy the alerts are.
- **Recall** — how completely the system finds the genuine safety signals.

A system can obtain **100% recall** by flagging every ticket, but its precision would be only 5% when the positive prevalence is 5%. Therefore recall should not be evaluated alone.

---

## Precision–Recall Tradeoff

[← Back to Contents](#contents)

### What it is

The classifier normally assigns each ticket a **score between 0 and 1**. A **threshold** converts that score into a positive or negative prediction.

Raising the decision threshold (more conservative “positive” calls) usually **raises precision** and **lowers recall**. Lowering it does the opposite.

```text
    Lower threshold  →  flags more tickets  →  ↑ recall, ↑ false positives, usually ↓ precision
    Higher threshold →  flags fewer tickets →  ↓ recall, ↓ false positives, usually ↑ precision
```

**Same classifier, different thresholds** (50 genuine signals in the set):

```text
    Threshold    TP     FP     Precision    Recall
       0.90      12      3       80%         24%
       0.70      30     30       50%         60%
       0.50      40     90       30.8%       80%
       0.40      44    156       22%         88%
       0.20      48    352       12%         96%
```

There is no universally correct threshold. Pick it on **validation** data from the relative costs of missed signals, false alerts, and available reviewer capacity. Disease screening often favors recall (or [F2](#f2-score)); spam blocking often favors precision. The [PR AUC](#pr-auc) summarizes the whole curve; the deployed threshold is a separate operational choice.

---

## F1 Score

[← Back to Contents](#contents)

### What it is

**F1** blends **precision** and **recall** into one score. The blend is called a **harmonic mean**.

**Harmonic mean:**  
Think of two test scores. A **normal average** adds them and divides by 2. A **harmonic mean** is a stricter average: if one score is awful, the combined score stays low — even if the other score is perfect.

**Why that matters for F1:** Precision = “when we say yes, are we right?” Recall = “did we catch the real yeses?” You want **both**. A model that never misses spam but also flags half your inbox (great recall, bad precision) should not get a glowing single score. Harmonic mean keeps F1 honest.

```text
    F1  =  2 × (Precision × Recall) / (Precision + Recall)
```

**Real example — spam filters on the same inbox**

Suppose there are **40 spam** and **60 ham** emails. Three filters:

**Filter A — excellent**

```text
    Flags 40 spam, all correct; misses none
    Precision = 40 / 40 = 1.0
    Recall    = 40 / 40 = 1.0

    Normal average  =  (1.0 + 1.0) / 2
                    =  1.0

    F1  =  2 × (1.0 × 1.0) / (1.0 + 1.0)
        =  2 × 1.0 / 2.0
        =  1.0
```

**Filter B — never flags spam** (afraid of false alarms)

```text
    Flags nothing as spam → catches 0 of the 40 spam
    Precision = 1.0   (no false alarms — it never cried wolf)
    Recall    = 0.0   (missed every spam email)

    Normal average  =  (1.0 + 0.0) / 2
                    =  0.5          ← looks “halfway fine”

    F1  =  2 × (1.0 × 0.0) / (1.0 + 0.0)
        =  2 × 0.0 / 1.0
        =  0.0          ← harmonic mean: one side failed, so F1 fails
```

**Filter C — pretty good, not perfect**

```text
    Correct spam flags TP = 24
    False alarms     FP =  6
    Missed spam      FN = 16

    Precision = 24 / (24 + 6)  = 24 / 30 = 0.80
    Recall    = 24 / (24 + 16) = 24 / 40 = 0.60

    Normal average  =  (0.80 + 0.60) / 2
                    =  1.40 / 2
                    =  0.70

    F1  =  2 × (0.80 × 0.60) / (0.80 + 0.60)
        =  2 × 0.48 / 1.40
        =  0.96 / 1.40
        ≈  0.686  (about 0.69)
```

Normal average said 0.70; F1 lands a bit closer to the weaker score (recall 0.60). Prefer F1 (or [PR AUC](#pr-auc)) over [accuracy](#accuracy) when classes are [imbalanced](#class-imbalance).

**Patient-safety tickets** (precision 30.8%, recall 80%):

```text
    F1  =  2 × (0.308 × 0.80) / (0.308 + 0.80)
        =  2 × 0.2464 / 1.108
        ≈  0.445   (44.5%)
```

F1 penalizes a model when either precision or recall is weak. It is useful for comparing classifiers when false positives and false negatives both matter. If missing a signal is substantially worse than an extra false alert, use [F2](#f2-score) instead.

---

## F2 Score

[← Back to Contents](#contents)

### What it is

**F2** also combines [precision](#precision) and [recall](#recall), but gives **recall more importance**. [F1](#f1-score) weights them equally.

```text
    F2  =  5 × (Precision × Recall) / ((4 × Precision) + Recall)
```

The “2” in F2 is the β in the general F-β score: recall is treated as **β² = 4** times as important as precision.

### Easy example

Same patient-safety counts (precision 30.8%, recall 80%):

```text
    F2  =  5 × (0.308 × 0.80) / ((4 × 0.308) + 0.80)
        =  5 × 0.2464 / (1.232 + 0.80)
        =  1.232 / 2.032
        ≈  0.606   (60.6%)
```

F2 is higher than F1 (44.5%) on the same model because the strong recall is rewarded. That may be appropriate for a patient-safety **screening** application when missing a genuine signal is substantially worse than sending reviewers an extra false alert. Choosing F2 is an explicit operational decision that recall matters more than precision. Tune the [threshold](#precisionrecall-tradeoff) on validation to the score you actually care about.

---

## PR AUC

[← Back to Contents](#contents)

### What it is

**PR AUC** is the **Area Under the Precision–Recall Curve**.

Build the curve by evaluating the classifier at many [thresholds](#precisionrecall-tradeoff) and plotting:

```text
    horizontal axis  →  Recall
    vertical axis    →  Precision
```

The curve answers a practical question: as the system tries to find a larger share of patient-safety signals, how much [precision](#precision) can it keep?

- High threshold → few, highly reliable alerts; many signals missed.
- Low threshold → nearly every signal caught; many false alerts.

**PR AUC** summarizes the whole curve as one number. A high PR AUC means the classifier can retrieve a large proportion of positives while keeping comparatively strong precision.

PR AUC does **not** pick the deployed threshold. Two models can have different PR AUC values, and you still have to evaluate the operating point separately on validation data.

**Random baseline.** The random PR AUC is about the **positive-class prevalence**. If 5% of tickets are positive, random ranking has expected precision ≈ 5%, so the baseline is near **0.05**. A PR AUC of 0.45 would be substantially better than random in that setting.

**Prevalence dependence.** The same model can have different PR AUC values at hospitals where signals occur at different rates. Always report PR AUC **with the positive-class prevalence**.

**Average Precision (AP)** is another common summary of the same curve. AP and trapezoidal PR AUC are closely related but not always numerically identical — do not treat them as interchangeable without saying which one you computed.

### Why it matters in ML

- Directly about precision and recall, so false-alert burden is visible.  
- Especially useful when positives are rare — see [class imbalance](#class-imbalance) and the comparison with [ROC AUC](#roc-auc).  
- Primary **threshold-independent** metric for the ticket safety classifier.

### Easy example

At 5% prevalence, random ranking sits near 0.05. A model with PR AUC **0.45** is far above that floor even if its [ROC AUC](#roc-auc) is only modestly above 0.50. The curve still does not tell you whether to ship threshold 0.50 or 0.20 — that is a reviewer-capacity decision.

---

## ROC AUC

[← Back to Contents](#contents)

### What it is

**ROC AUC** is the **Area Under the Receiver Operating Characteristic Curve**.

The ROC curve plots:

```text
    horizontal axis  →  False-positive rate   FPR = FP / (FP + TN)
    vertical axis    →  True-positive rate    TPR = Recall = TP / (TP + FN)
```

Using the 1,000-ticket example:

```text
    FPR  =  90 / (90 + 860)  =  9.5%
```

At threshold 0.50, the ROC point says: the classifier detects **80%** of genuine safety signals while incorrectly flagging **9.5%** of genuinely negative tickets.

ROC AUC measures how well the model **ranks** positives above negatives across all thresholds. Probabilistic reading:

```text
    ROC AUC = 0.85  →  a random positive ticket scores higher than a
                       random negative ticket about 85% of the time
```

```text
    0.50  →  random ranking
    1.00  →  perfect ranking
```

ROC AUC is **not** [accuracy](#accuracy). It does not mean the model is correct on that percentage of tickets.

### Why ROC AUC can look too good on imbalanced data

The false-positive rate divides false positives by the **large** number of actual negatives. Example: 100,000 tickets, 5,000 positive, 95,000 negative. Recall 80%, FPR 5%:

```text
    True signals caught   =  5,000 × 0.80  =  4,000
    False alerts          =  95,000 × 0.05 =  4,750

    Precision  =  4,000 / (4,000 + 4,750)  =  45.7%
```

A 5% FPR sounds small, but it produces **more false alerts than true alerts**. That is why [PR AUC](#pr-auc) is often more operationally informative than ROC AUC when positives are rare.

### PR AUC versus ROC AUC

| | [PR AUC](#pr-auc) | ROC AUC |
| --- | --- | --- |
| Main question | When we retrieve signals, how pure is the alert list? | Does the model rank genuine signals above negatives? |
| Focus | Precision and recall | Recall vs false-positive rate |
| Random baseline | ≈ positive prevalence | 0.50 |
| Prevalence | Changes when class rates change | Less directly affected |
| Rare positives | False-alert burden is visible | Can look optimistic |

For the patient-safety classifier, treat **PR AUC as the primary threshold-independent metric** and ROC AUC as a **secondary** ranking / separation measure.

**Model comparison.** A DNN and LinearSVC might score:

```text
                  ROC AUC    PR AUC
    DNN             0.93       0.32
    LinearSVC       0.90       0.47
```

Looking only at ROC AUC suggests the DNN is stronger. The higher PR AUC says LinearSVC concentrates genuine signals nearer the top of the alert list with fewer negatives mixed in — often more useful for a human-review workflow. Full report checklist: [evaluating the Keras classifier](#evaluating-the-keras-classifier).

### Why it matters in ML

- Useful ranking diagnostic; easy to explain as “positives score higher than negatives.”  
- Do not ship from ROC AUC alone on a rare-event queue.  
- Always pair it with PR AUC, a confusion matrix, and the operating [threshold](#precisionrecall-tradeoff).

---

## Patient Safety Signal Detector

[← Back to Contents](#contents)

This application detects patient-safety signals from hospital IT tickets.

The **Keras** pipeline currently being trained is **binary classification**. It concatenates each ticket’s short description, description, and work notes, vectorizes that text, and trains a dense neural network to predict whether the ticket is a patient-safety signal:

```text
    short description + description + work notes
            │
            ▼
    vectorize the combined text
            │
            ▼
    train a dense [Keras](#keras) net on (vector, 0/1 label)
            │
            ▼
    P(ticket is a patient-safety signal)
```

That pipeline is a valid **predictive** classifier. How to score it — and why [accuracy](#accuracy) and [ROC AUC](#roc-auc) can mislead — is in [evaluating the Keras classifier](#evaluating-the-keras-classifier). Two overfitting risks are built in: [class imbalance](#class-imbalance) (about 90–95% of tickets may be negative) and high [model capacity](#counting-trainable-parameters) relative to the number of expert-labeled rows.

The per-record **product** decision is still **Evidence Present**: **Yes**, **Maybe**, or **No**. Pathway labels are filled only if the main category is a yes.

An earlier embedding sketch of the same net:

```text
    expert-labeled incidents
            │
            ▼
    convert each record to an [embedding](#text-embeddings)
            │
            ▼
    train a dense [Keras](#keras) net on (embedding, label)
            │
            ▼
    classify new incidents
```

A **dense** net (fully connected `Dense` layers in Keras — not the same thing as “deep”) on frozen embeddings or TF–IDF can emit a probability or a Yes / Maybe / No. It cannot emit the evidence span, pathway labels, or rationale. It also does not apply the written codebook: it only imitates past clicks. Three classes instead of two does not make the net worse; it also does not make the net the product. The codebook is still the definition of a signal.

The written rules live in [SCORING_PROMPT_TEMPLATE.md](SCORING_PROMPT_TEMPLATE.md) (REDACTED Annotation Guidelines v0.2). That file is already a scoring program: remove every human label, send only ticket text, get JSON back, compare `score` to the held-out Evidence Present. **Use that template as the main scorer.** A trained model is only a simple baseline, or a first pass that skips obvious tickets. See [what I would use](#official-scoring-prompt-what-i-would-use).

A more complicated model is not automatically more accurate. [RAG](#rag) finds similar text; it does not decide the class. A neural net is not more scientific than [logistic regression](#logistic-regression). Keep an extra piece only if it does better on **held-out human labels**, using the template’s numbers: exact match on Yes / Maybe / No, [recall](#recall) on **Yes**, how often the JSON is invalid, and pathway-field accuracy where a human label exists.

---

### Embeddings plus a neural network

The architecture from the stack pages:

```text
    expert-labeled records  →  embeddings  →  dense Keras net  →  classification
```

Example shape (illustrative, not a prescription):

```python
model = keras.Sequential([
    layers.Input(shape=(embed_dim,)),      # e.g. 768 or 1024
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(1, activation="sigmoid"), # P(safety signal)
])
```

This is valid. It is a [shallow, fairly wide](#shallow-vs-wide-vs-deep-networks) net on a frozen feature map. The net learns a nonlinear function of those features. With enough labels and a real nonlinear boundary, extra capacity can help. See [Keras](#keras), [activation functions](#activation-functions), [loss](#loss-functions), [gradient descent](#gradient-descent).

**When it may be justified**

- Labeled *n* is large relative to the **trainable** parameter count (not the embedder’s frozen weights). Count them with `model.summary()` — see [counting trainable parameters](#counting-trainable-parameters).
- Ablations show a reproducible lift over logistic / SVM / XGBoost on the same embeddings and the same test set.
- A multi-task head (signal + type + harm) needs a shared trunk.
- You will calibrate and threshold, not just take argmax.

**When it adds cost without lift**

| Concern | What goes wrong |
| --- | --- |
| Small *n*, fat embedding | A 768-D vector and 400 labels: the net memorizes. See [overfitting](#overfitting-and-generalization). |
| Linearly separable embeddings | Extra layers approximate a hyperplane. |
| Calibration | Overconfident scores; 0.97 that is really 0.70. |
| Training complexity | Seeds, early stopping, GPU vs CPU drift, metric shopping. |
| Maintenance | New rubric means relabel, retrain, and revalidate. |
| Explainability | Hidden units are not criteria. Reviewers want the evidence span. |
| Inference / reproducibility | Heavier than `predict_proba` on a logreg; harder to pin a hash. |

Decide from the [head-to-head](#head-to-head-evaluation), not from depth. A common result:

```text
    embeddings + logistic   93.1%  accuracy   (better: [PR AUC](#pr-auc))
    embeddings + XGBoost    93.8%
    embeddings + Keras      93.9%
```

A 0.1 point lift is not a reason to keep a neural training stack unless other constraints (multi-task, on-device, existing infra) require it.

---

### Evaluating the Keras classifier

This section is the scorecard for the **binary** pipeline: concatenated short description + description + work notes, vectorized, then a dense [Keras](#keras) net that emits *P*(patient-safety signal). The codebook / LLM methods above still need the three-class report. This net needs a 0/1 report.

**Why the usual headlines lie here**

1. **[Class imbalance](#class-imbalance).** About 90–95% of tickets may be negative. Always predicting “not a signal” is 90–95% [accurate](#accuracy) and catches nothing.
2. **[Capacity](#counting-trainable-parameters).** Vectorized text can create tens of thousands of features while labeled rows are few. Print `model.summary()` and read **Trainable params**. A `Dense(128)` on 10,000 inputs is already 1,280,128 parameters. A high count is a *risk*; the *evidence* of [overfitting](#overfitting-and-generalization) is a large gap between training scores and unseen validation or test scores.

**Dataset roles**

```text
    Training set    →  learn weights and biases
    Validation set  →  compare models, tune hyperparameters, pick the
                       probability threshold, decide when to stop
    Test set        →  frozen until development is done; final unbiased score
```

Use **stratified** splits (or stratified cross-validation) so each slice keeps a similar positive rate. Overfitting may be occurring when training loss keeps falling while validation loss rises, or when training metrics are substantially better than validation and test.

**Recommended report — every candidate model**

1. Number and percentage of positive and negative tickets (prevalence).
2. Trainable parameter count (`model.summary()` for a net; say “linear” for LinearSVC).
3. Confusion matrix: TP, FP, FN, TN.
4. Positive-class [precision](#precision).
5. Positive-class [recall](#recall).
6. [F1](#f1-score).
7. [F2](#f2-score) — if missing a signal is worse than an extra false alert.
8. [PR AUC](#pr-auc) as the **primary** threshold-independent metric.
9. [ROC AUC](#roc-auc) as a **secondary** ranking metric.
10. The selected classification [threshold](#precisionrecall-tradeoff).
11. Operational results **at that threshold**.
12. Training, validation, and test results **separately** so overfitting is visible.

Also report Average Precision if you compute it, and say so — AP and trapezoidal PR AUC are close but not always identical.

**Translate the numbers.** Clinical and business readers should not have to decode F2. Example:

> At the selected threshold, the classifier identifies 80 out of every 100 patient-safety signals, misses 20, and sends reviewers 260 tickets, of which 80 are genuine.

That is the 1,000-ticket walk-through (TP=40, FN=10, FP=90, 130 alerts) scaled to a “per 100 signals” sentence. Same facts as precision 30.8% and recall 80%.

**PR AUC vs ROC AUC on this queue**

[PR AUC](#pr-auc) asks: when the system retrieves signals, how pure is the alert list? [ROC AUC](#roc-auc) asks: does the model generally rank genuine signals above negatives? With rare positives, ROC AUC can look strong because FPR divides by a huge negative count. Treat PR AUC as the operational ranking metric; keep ROC AUC as a secondary separation score. Always publish prevalence next to PR AUC (random PR AUC ≈ prevalence; 0.45 is a large lift if only 5% of tickets are positive).

**Model-comparison example**

```text
                  ROC AUC    PR AUC
    DNN             0.93       0.32
    LinearSVC       0.90       0.47
```

ROC AUC alone says the DNN is stronger. The higher PR AUC says LinearSVC puts genuine signals nearer the top of the review list with fewer negatives mixed in. For a human-review workflow, LinearSVC may be the more useful model. Decide from this table plus the threshold you would actually ship — not from ROC AUC.

**Overfitting example**

```text
                    ROC AUC     PR AUC
    Training          0.99        0.96
    Validation        0.78        0.19
    Test              0.76        0.16
```

The net has memorized the training records. It does not generalize to new tickets. Do not ship it. Shrink the net, add [regularization](#regularization) / dropout / early stopping, get more diverse labels, or switch to a linear head on the same vectors — then re-read the same twelve-line report on train, val, and test.

**Threshold is a product choice.** The net emits a score in [0, 1]. Lowering the cutoff raises recall and false alerts; raising it does the opposite. There is no universally correct cutoff. Pick it on **validation** from missed-signal cost, false-alert cost, and reviewer capacity. Then quote test metrics **at that frozen cutoff**. Full numeric table: [precision–recall tradeoff](#precisionrecall-tradeoff).

---

