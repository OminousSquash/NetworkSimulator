"""Delay models: how long one message takes to cross one link.

A model is asked for a fresh delay every time a message enters the link
(`sample()`), and exposes its `mean`, which routing uses to pick paths.

Config forms accepted by `delay_from_config`:
    0.0003                                          constant, in seconds
    {model: constant, delay: 0.0003}
    {model: jitter, base: 0.0003, jitter: 0.00002}  base + Exp(mean=jitter)
"""

from abc import ABC, abstractmethod

import numpy as np


class DelayModel(ABC):
    @abstractmethod
    def sample(self) -> float:
        """Delay in seconds for the next message to enter the link."""

    @property
    @abstractmethod
    def mean(self) -> float:
        """Expected delay in seconds. Used for routing, never for timing."""


class Constant(DelayModel):
    def __init__(self, delay: float):
        if delay < 0:
            raise ValueError(f"delay must be >= 0, got {delay}")
        self.delay = float(delay)

    def sample(self) -> float:
        return self.delay

    @property
    def mean(self) -> float:
        return self.delay

    def __repr__(self) -> str:
        return f"Constant({self.delay})"


class Jitter(DelayModel):
    """A fixed propagation delay plus a random queueing delay.

    The extra part is exponential with mean `jitter`: usually small,
    occasionally large, never negative. It is drawn from its own seeded
    generator, so runs stay reproducible.
    """

    def __init__(self, base: float, jitter: float, rng: np.random.Generator):
        if base < 0 or jitter < 0:
            raise ValueError(f"base and jitter must be >= 0, got base={base}, jitter={jitter}")
        self.base = float(base)
        self.jitter = float(jitter)
        self.rng = rng

    def sample(self) -> float:
        if self.jitter == 0:
            return self.base
        return self.base + float(self.rng.exponential(self.jitter))

    @property
    def mean(self) -> float:
        return self.base + self.jitter

    def __repr__(self) -> str:
        return f"Jitter(base={self.base}, jitter={self.jitter})"


def _number(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if value < 0:
        raise ValueError(f"{what} must be >= 0, got {value}")
    return float(value)


def delay_from_config(spec, rng: np.random.Generator) -> DelayModel:
    """Turn a config value into a DelayModel. Raises ValueError if malformed."""
    if not isinstance(spec, dict):
        return Constant(_number(spec, "delay"))

    model = spec.get("model")
    expected = {"constant": {"model", "delay"}, "jitter": {"model", "base", "jitter"}}
    if model not in expected:
        raise ValueError(f"unknown delay model {model!r}; expected one of {sorted(expected)}")
    keys = set(spec)
    if keys != expected[model]:
        missing, extra = expected[model] - keys, keys - expected[model]
        raise ValueError(f"{model} delay: missing {sorted(missing)}, unexpected {sorted(extra)}")

    if model == "constant":
        return Constant(_number(spec["delay"], "delay"))
    return Jitter(_number(spec["base"], "base"), _number(spec["jitter"], "jitter"), rng)
