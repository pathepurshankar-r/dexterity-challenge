"""Box-sequence sampler backed by the scraped empirical distribution.

Loads ``data/box_distribution.jsonl`` (from Phase 6b) and samples
sequences with replacement. If the file doesn't exist yet,
``EmpiricalBoxSampler.fallback_uniform`` returns a synthetic sampler
with roughly Dexterity-shaped distribution parameters — so Phase 6c
tests don't block on the scrape finishing.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

DEFAULT_PATH = Path("data/box_distribution.jsonl")


class EmpiricalBoxSampler:
    """Samples ``{id, dimensions, weight}`` dicts from a scraped
    empirical distribution, with replacement.

    ``id`` in sampled sequences is synthesised (``"sampled-<i>"``) to
    avoid collisions with the scrape source; only the dims + weight are
    resampled.
    """

    def __init__(self, boxes: list[dict], *, name: str = "empirical"):
        if not boxes:
            raise ValueError("boxes list is empty")
        self._boxes = boxes
        self.name = name

    @classmethod
    def from_jsonl(cls, path: str | Path = DEFAULT_PATH) -> "EmpiricalBoxSampler":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"{p} not found. Run scripts/scrape_box_distribution.py first, "
                f"or call EmpiricalBoxSampler.fallback_uniform()."
            )
        boxes: list[dict] = []
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            try:
                b = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(b.get("dimensions"), list) and len(b["dimensions"]) == 3:
                boxes.append(b)
        if not boxes:
            raise ValueError(f"no valid boxes found in {p}")
        return cls(boxes, name=f"empirical:{p.name}:{len(boxes)}")

    @classmethod
    def fallback_uniform(
        cls,
        n: int = 5000,
        *,
        lo: float = 0.12,
        hi: float = 0.60,
        seed: int | None = 0,
    ) -> "EmpiricalBoxSampler":
        """Synthetic fallback: uniform dims in [lo, hi]^3. Used while the
        real scrape is still running, so Phase 6c tests don't block.
        Dim range chosen to roughly match Phase 5 observations (mean
        ~0.315, we saw [0.073, 0.805])."""
        rng = random.Random(seed)
        boxes = []
        for i in range(n):
            dims = [rng.uniform(lo, hi) for _ in range(3)]
            boxes.append({"id": f"fallback-{i}", "dimensions": dims, "weight": 1.0})
        return cls(boxes, name=f"fallback_uniform(n={n})")

    def sample_sequence(self, length: int, *, seed: int | None = None) -> list[dict]:
        rng = random.Random(seed)
        return [
            {
                "id": f"sampled-{i}",
                "dimensions": list(rng.choice(self._boxes)["dimensions"]),
                "weight": rng.choice(self._boxes).get("weight", 1.0),
            }
            for i in range(length)
        ]

    def __len__(self) -> int:
        return len(self._boxes)
