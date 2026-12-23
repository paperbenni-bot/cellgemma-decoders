"""Fixed CellGemma sampling configuration and seed scheduling."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SamplingConfig:
    """Canonical CellGemma stochastic sampling config (T=0.7, top_k=64, top_p=0.95)."""

    temperature: float = 0.7
    top_k: int = 64
    top_p: float = 0.95
    min_p: float = 0.0
    max_new_tokens: int = 8192
    base_seed: int = 1000
    samplers: tuple[str, ...] = ("temperature", "top_k", "top_p")
    stop: tuple[str, ...] = ("<eos>", "<turn|>")

    def as_dict(self) -> dict[str, object]:
        return {
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "min_p": self.min_p,
            "max_new_tokens": self.max_new_tokens,
            "base_seed": self.base_seed,
            "samplers": list(self.samplers),
            "stop": list(self.stop),
        }


@dataclass(frozen=True)
class SeedSchedule:
    """Deterministic per-draw seeds matching reproduction ``run_cellgemma.py``.

    Reproduction uses ``base_seed + condition_index * max(100, m_samples) + draw``.
    For all M <= 100 this is ``base_seed + 100 * condition_index + draw``.
    """

    base_seed: int = 1000
    m_samples: int = 16
    _stride: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_stride", max(100, int(self.m_samples)))

    def seed_for(self, condition_index: int, draw_index: int) -> int:
        return (
            int(self.base_seed) + int(condition_index) * self._stride + int(draw_index)
        )
