#!/usr/bin/env python3
"""Rebuild KERAS.ipynb so it contains the KERAS.md / KERAS.html notes plus the existing code cells."""

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD_PATH = HERE / "KERAS.md"
NB_PATH = HERE / "KERAS.ipynb"

SECTION_FOR_HEADING = {
    "Setup and backend": "0",
    "A Sequential stack": "1",
    "Binary classification with compile, fit, evaluate, predict": "2",
    "MNIST convnet": "3",
    "Functional API": "4",
    "Callbacks: early stopping and checkpoints": "5",
    "Overfitting on purpose": "6",
    "Imbalanced metrics": "7",
    "Save and reload": "8",
}

COMPILE_LINE = (
    "2. **`compile`** — the layers are already a function "
    "$\\hat{y} = f(x; \\theta)$, with $\\theta$ the weights. "
    "This call names the **loss** $L(y, \\hat{y})$, the number that scores "
    "how far $\\hat{y}$ is from the label $y$, and the **optimizer**, the update "
    "$\\theta \\leftarrow \\theta - \\alpha \\nabla_\\theta L$ that moves those weights. "
    "Here the loss is [binary cross-entropy](#cross-entropy) and the optimizer is Adam "
    "(that downhill step, with a step size that adapts per weight). "
    "No ticket rows yet, so $L$ is named here and evaluated inside `fit`."
)

GLOSSARY_COMPILE = (
    "| **compile** | Name two functions of the network $\\hat{y} = f(x; \\theta)$. "
    "The **loss** is $L(y, \\hat{y})$. The **optimizer** is "
    "$\\theta \\leftarrow \\theta - \\alpha \\nabla_\\theta L$. "
    "Does not train. Does not use your data. |"
)


def cell_source(cell):
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return src


def md_cell(text: str) -> dict:
    text = text.strip() + "\n"
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def heading_title(block: str) -> str:
    first = block.splitlines()[0]
    return re.sub(r"^#{2,3}\s+", "", first).strip()


def tidy(text: str) -> str:
    text = re.sub(r"^\*\*Then run:\*\*.*\n\n?", "", text, flags=re.M)
    text = text.replace(
        "2. **`compile`** — choose the [loss](#loss-functions) and the optimizer (here Adam). Still no ticket data.",
        COMPILE_LINE,
    )
    text = text.replace(
        "| **compile** | Choose the **loss** (how to score a wrong guess) and the **optimizer** (how to change weights). Does not train. Does not use your data. |",
        GLOSSARY_COMPILE,
    )
    text = text.replace(
        "This file is the notes. [KERAS.ipynb](KERAS.ipynb) is where you run the code. They use the same section numbers (0 through 8). Read a section here, then run that section in the notebook. Later notebook cells reuse variables from earlier cells (`model`, `clf`, the MNIST images, `fn`), so run them in order.\n\n"
        "This HTML is a companion to the [Machine Learning](../MACHINE_LEARNING/ML.md) book. After section 8 you will find extra reference pages copied from that book. You do not need those extra pages to finish the notebook. Use them when you want a longer explanation of a word.\n\n"
        "The notebook examples are short and run on a CPU. They are adapted from [keras-team/keras-io](https://github.com/keras-team/keras-io).",
        "These notes are the same text as [KERAS.html](KERAS.html). The code cells below are the runs that text describes. Section numbers match (0 through 8). Run the code cells in order: later cells reuse `model`, `clf`, the MNIST images, and `fn`.\n\n"
        "After section 8, the reference pages (loss, gradient descent, metrics, the patient-safety detector, and the rest) are included in this notebook. They come from the [Machine Learning](../MACHINE_LEARNING/ML.md) book. You can train the numbered sections without reading every reference page.\n\n"
        "The examples are short and run on a CPU. They are adapted from [keras-team/keras-io](https://github.com/keras-team/keras-io).",
    )
    text = text.replace(
        "Follow the **same numbers** in this HTML and in [KERAS.ipynb](KERAS.ipynb). Do not skip ahead in the notebook: later cells reuse objects from earlier ones (`model`, `clf`, MNIST arrays, `fn`).",
        "Follow the numbers in order. Later code cells reuse objects from earlier ones (`model`, `clf`, MNIST arrays, `fn`).",
    )
    text = text.replace("Then run in the notebook", "Code cells in this notebook")
    text = text.replace("[← Back to Contents](#contents)\n\n", "")
    return text


def split_h2(md: str):
    parts = re.split(r"\n(?=## )", md)
    return parts


def split_h3(block: str):
    bits = re.split(r"\n(?=### )", block)
    return [b.strip() for b in bits if b.strip()]


def main():
    raise SystemExit(
        "Disabled. KERAS.ipynb already contains the notes. "
        "Running this would replace that notebook."
    )
    return
    md = MD_PATH.read_text(encoding="utf-8")
    old = json.loads(NB_PATH.read_text(encoding="utf-8"))

    buckets = {str(i): [] for i in range(9)}
    current = None
    for cell in old["cells"]:
        src = cell_source(cell)
        if cell["cell_type"] == "markdown":
            m = re.match(r"## (\d+)\.", src)
            if m:
                current = m.group(1)
        elif cell["cell_type"] == "code" and current in buckets:
            # Drop stored outputs so the file stays a tutorial, not a run log.
            fresh = {
                "cell_type": "code",
                "execution_count": None,
                "metadata": cell.get("metadata") or {},
                "outputs": [],
                "source": cell["source"],
            }
            buckets[current].append(fresh)

    intro, *sections = split_h2(md)
    cells = []

    intro = tidy(intro)
    intro = intro.replace("# Keras companion", "# Keras tutorial")
    cells.append(md_cell(intro))

    for block in sections:
        title = heading_title(block)
        block = tidy(block)
        for piece in split_h3(block):
            cells.append(md_cell(piece))
        key = SECTION_FOR_HEADING.get(title)
        if key:
            cells.extend(buckets[key])

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": old.get("metadata")
        or {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }
    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    n_md = sum(1 for c in cells if c["cell_type"] == "markdown")
    print(f"cells={len(cells)} markdown={n_md} code={n_code}")
    missing = [k for k, v in buckets.items() if not v]
    print("sections missing code:", missing)


if __name__ == "__main__":
    main()
