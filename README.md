# Analytical Sequential Hopfield Language Model

This repository contains a compact research implementation of a sequential
Hopfield network used as a generative memory over PDF text. It is an analytical
associative-memory model: fitting stores cue/target associations directly, and
querying evaluates the closed-form Hopfield field without gradient descent.

## Model

The PDF is tokenized and each vocabulary item is assigned a deterministic
bipolar hypervector in `{−1, +1}^N`. A sliding window of `t` token vectors is a
cue, and the immediately following token vector is its target.

For the current context state `s`, recall evaluates

```text
k(x, s) = (xᵀs / (tN) + c)^d
h(s)    = Σμ k(xμ, s)yμ
s_next  = sign(h(s))
```

where `xμ` is a stored cue, `yμ` is its next-token target, `d` is the polynomial
degree, and `c` is the kernel bias. The next state is decoded to the vocabulary
hypervector with the largest dot product. Its state then enters the rolling
context and recall repeats autoregressively.

The implementation groups repeated target tokens before forming `h(s)` and
factors cue dot products by context position. These are exact algebraic
rearrangements that avoid materializing a large `(tokens × context × dimension)`
floating-point cue matrix.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment, then install the two runtime dependencies:

```bash
python -m pip install numpy pypdf
```

## Query a PDF

For normal use, place `Kernel Logistic Regression.pdf` beside the Python file
and run:

```bash
python hopfield_language_model.py
```

The program asks for a prompt and generates 30 additional words:

```text
Enter prompt (at least 4 words): kernel methods provide a

Loading model from: Kernel Logistic Regression.pdf
...

Answer:
kernel methods provide a ...
```

The prompt must contain at least as many words as the context size (four by
default). Only the final context window seeds the network.

For experiments, a different PDF or configuration can still be supplied:

```powershell
python .\hopfield_language_model.py ".\MHN Memory Analysis.pdf" --prompt "modern hopfield networks provide" --max-new-tokens 50
```

Optional model settings are:

- `--context-size`: number of preceding tokens in each cue
- `--dimension`: bipolar hypervector width
- `--degree`: polynomial-kernel degree
- `--bias`: polynomial-kernel bias
- `--seed`: reproducible vocabulary-vector seed

The implementation uses NumPy so it runs without a GPU or machine-learning
framework. Large documents and long generations can still take time because
each generated token evaluates every stored association analytically.

## Use from Python

```python
from hopfield_language_model import (
    AnalyticalSequentialHopfield,
    HopfieldConfig,
)

config = HopfieldConfig(context_size=4, dimension=1024, degree=3)
model = AnalyticalSequentialHopfield.from_pdf(
    "Kernel Logistic Regression.pdf",
    config,
)

completion = model.query("kernel methods provide a", max_new_tokens=20)
print(completion)
```

## Scope and limitations

- This is a research demonstration of associative sequence recall, not a
  transformer or a general-purpose question-answering system.
- Output quality depends strongly on PDF extraction quality, corpus size,
  context, hypervector dimension, and kernel degree.
- Image-only/scanned PDFs require OCR before use.
- The model is rebuilt from the PDF each time the CLI runs; checkpoint
  serialization is intentionally outside this minimal example.

The original exploratory notebooks are retained separately as research history.
The clean module contains no API keys, external embedding-service dependency,
hard-coded machine paths, plotting code, or experiment-only branches.
