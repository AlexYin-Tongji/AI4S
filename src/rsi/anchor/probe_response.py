"""Outcome spaces for registered probe predictions and information gain."""
from typing import Literal


ProbeResponseMode = Literal["categorical", "conditional_binary"]


def joint_probe_distribution(probabilities: list[float], mode: ProbeResponseMode) -> list[float]:
    """P(row, outcome) for uniformly assigned conditions, preserving absolute event probabilities."""
    if mode == "categorical":
        return list(probabilities)
    if mode != "conditional_binary" or not probabilities or not all(0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid conditional Bernoulli probabilities or outcome mode.")
    count = len(probabilities)
    return [value / count for p in probabilities for value in (1.0 - p, p)]
