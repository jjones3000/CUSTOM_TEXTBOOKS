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

FRONT = r'''# Keras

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
