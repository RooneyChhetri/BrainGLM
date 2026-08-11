"""Analytical sequential Hopfield memory for text generation.

The model stores sliding token windows as cues and the following tokens as
targets. At query time, a polynomial kernel weights every stored cue and the
weighted targets form the next Hopfield state. No gradient-based training is
used.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from pypdf import PdfReader


TOKEN_PATTERN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
DEFAULT_PDF = Path(__file__).with_name("Kernel Logistic Regression.pdf")
DEFAULT_NEW_TOKENS = 30


def extract_pdf_text(pdf_path: str | Path) -> str:
    """Extract text from every page of a PDF."""
    path = Path(pdf_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, received: {path}")

    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if not text.strip():
        raise ValueError(
            "The PDF contains no extractable text. "
            "Scanned PDFs must be OCR-processed first."
        )
    return text


def tokenize(text: str) -> list[str]:
    """Return lower-case word tokens while retaining internal apostrophes."""
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


@dataclass(frozen=True)
class HopfieldConfig:
    """Configuration for :class:`AnalyticalSequentialHopfield`."""

    context_size: int = 4
    dimension: int = 1024
    degree: int = 3
    bias: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.context_size < 1:
            raise ValueError("context_size must be at least 1")
        if self.dimension < 1:
            raise ValueError("dimension must be at least 1")
        if self.degree < 1:
            raise ValueError("degree must be at least 1")


class AnalyticalSequentialHopfield:
    """A windowed, polynomial-kernel sequential Hopfield language model.

    Each vocabulary item receives a reproducible bipolar vector in ``{-1, +1}``.
    Given a context state ``s``, the next state is computed analytically as::

        h(s) = sum_mu k(cue_mu, s) * target_mu
        next_state = sign(h(s))

    where ``k(x, s) = (x @ s / len(x) + bias) ** degree``. The positive
    normalization factor prevents overflow and does not change the result's
    sign when ``bias == 0``.
    """

    def __init__(self, config: HopfieldConfig | None = None) -> None:
        self.config = config or HopfieldConfig()

        self.vocabulary: list[str] = []
        self.word_to_id: dict[str, int] = {}
        self._embeddings: np.ndarray | None = None
        self._context_ids: np.ndarray | None = None
        self._target_ids: np.ndarray | None = None
        self.token_count = 0

    @classmethod
    def from_pdf(
        cls,
        pdf_path: str | Path,
        config: HopfieldConfig | None = None,
    ) -> "AnalyticalSequentialHopfield":
        """Create and fit a model from a text-based PDF."""
        model = cls(config)
        model.fit(extract_pdf_text(pdf_path))
        return model

    def fit(self, text: str) -> "AnalyticalSequentialHopfield":
        """Store all sliding cue/next-token pairs from ``text``."""
        tokens = tokenize(text)
        t = self.config.context_size
        if len(tokens) <= t:
            raise ValueError(
                f"The corpus needs at least {t + 1} tokens; found {len(tokens)}"
            )

        self.vocabulary = sorted(set(tokens))
        self.word_to_id = {
            word: index for index, word in enumerate(self.vocabulary)
        }
        token_ids = np.asarray(
            [self.word_to_id[word] for word in tokens],
            dtype=np.int64,
        )

        self._embeddings = self._make_vocabulary_embeddings(self.vocabulary)
        # Every row is a t-token cue; the aligned target is the next token.
        self._context_ids = np.lib.stride_tricks.sliding_window_view(
            token_ids, t
        )[:-1].copy()
        self._target_ids = token_ids[t:].copy()
        self.token_count = len(tokens)
        return self

    def _make_vocabulary_embeddings(self, words: Sequence[str]) -> np.ndarray:
        vectors = [self._bipolar_vector(word) for word in words]
        return np.stack(vectors)

    def _bipolar_vector(self, word: str) -> np.ndarray:
        """Create a stable vector without relying on Python's randomized hash."""
        material = f"{self.config.seed}:{word.lower()}".encode("utf-8")
        digest = hashlib.sha256(material).digest()
        word_seed = int.from_bytes(digest[:8], "little")
        generator = np.random.default_rng(word_seed)
        bits = generator.integers(
            0,
            2,
            size=self.config.dimension,
            dtype=np.int8,
        )
        return (bits * 2 - 1).astype(np.float32)

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if (
            self._embeddings is None
            or self._context_ids is None
            or self._target_ids is None
        ):
            raise RuntimeError("Fit the model before querying it")
        return self._embeddings, self._context_ids, self._target_ids

    def _vector_for_word(self, word: str) -> np.ndarray:
        embeddings, _, _ = self._require_fitted()
        word_id = self.word_to_id.get(word.lower())
        if word_id is not None:
            return embeddings[word_id]
        return self._bipolar_vector(word)

    def _next_state(self, state: np.ndarray) -> np.ndarray:
        """Evaluate the analytical field for all stored memories."""
        embeddings, context_ids, target_ids = self._require_fitted()
        t = self.config.context_size

        # Dot products factor by context position. Looking up the appropriate
        # vocabulary row is exactly equivalent to materializing every flattened
        # cue, but uses much less memory for long documents.
        similarities_by_position = embeddings @ state.T  # [vocab, t]
        positions = np.arange(t)
        overlaps = similarities_by_position[context_ids, positions].sum(axis=1)
        overlaps = overlaps / float(t * self.config.dimension)
        kernel_weights = np.power(
            overlaps + self.config.bias, self.config.degree
        )

        # Sum weights for repeated target tokens before forming the field. This
        # is algebraically identical to sum_mu weight_mu * target_mu.
        target_weights = np.zeros(len(self.vocabulary), dtype=np.float32)
        np.add.at(target_weights, target_ids, kernel_weights)
        field = target_weights @ embeddings
        return np.where(field >= 0, 1.0, -1.0).astype(np.float32)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_NEW_TOKENS,
    ) -> list[str]:
        """Generate tokens after ``prompt`` using deterministic recall."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        prompt_tokens = tokenize(prompt)
        t = self.config.context_size
        if len(prompt_tokens) < t:
            raise ValueError(
                f"Prompt needs at least {t} tokens; found {len(prompt_tokens)}"
            )

        embeddings, _, _ = self._require_fitted()
        state = np.stack(
            [self._vector_for_word(word) for word in prompt_tokens[-t:]]
        )
        output = prompt_tokens.copy()

        for _ in range(max_new_tokens):
            next_state = self._next_state(state)
            # Bipolar vectors have equal norms, so maximum dot product is also
            # nearest-neighbor decoding by cosine similarity/Hamming distance.
            next_id = int(np.argmax(embeddings @ next_state))
            output.append(self.vocabulary[next_id])
            state = np.concatenate((state[1:], next_state[None, :]), axis=0)

        return output

    def query(
        self,
        prompt: str,
        max_new_tokens: int = DEFAULT_NEW_TOKENS,
    ) -> str:
        """Return a generated completion as a single string."""
        return " ".join(self.generate(prompt, max_new_tokens=max_new_tokens))

    @property
    def memory_count(self) -> int:
        """Number of stored cue/target associations."""
        return max(0, self.token_count - self.config.context_size)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query an analytical sequential Hopfield model trained on a PDF."
    )
    parser.add_argument(
        "pdf",
        nargs="?",
        type=Path,
        default=DEFAULT_PDF,
        help=(
            "path to a text-based PDF "
            "(default: Kernel Logistic Regression.pdf beside this script)"
        ),
    )
    parser.add_argument(
        "--prompt",
        help="text used to seed recall; omitted by default for an interactive prompt",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_NEW_TOKENS,
        help=f"number of tokens to generate (default: {DEFAULT_NEW_TOKENS})",
    )
    parser.add_argument("--context-size", type=int, default=4)
    parser.add_argument("--dimension", type=int, default=1024)
    parser.add_argument("--degree", type=int, default=3)
    parser.add_argument("--bias", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def read_prompt(context_size: int) -> str:
    """Read and validate a prompt from the terminal."""
    while True:
        try:
            prompt = input(
                f"works best if you say a phrase from the memorized corpus :P \n Enter prompt (at least {context_size} words):"
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNo prompt entered.")
            raise SystemExit(0) from None

        word_count = len(tokenize(prompt))
        if word_count >= context_size:
            return prompt
        print(
            f"Please enter at least {context_size} words "
            f"(received {word_count})."
        )


def main() -> None:
    args = build_parser().parse_args()
    config = HopfieldConfig(
        context_size=args.context_size,
        dimension=args.dimension,
        degree=args.degree,
        bias=args.bias,
        seed=args.seed,
    )
    prompt = args.prompt or read_prompt(config.context_size)

    print(f"\nLoading model from: {args.pdf}")
    model = AnalyticalSequentialHopfield.from_pdf(args.pdf, config)
    print(
        f"Loaded {model.token_count:,} tokens, {len(model.vocabulary):,} words, "
        f"and {model.memory_count:,} sequential memories."
    )
    answer = model.query(prompt, max_new_tokens=args.max_new_tokens)
    print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
