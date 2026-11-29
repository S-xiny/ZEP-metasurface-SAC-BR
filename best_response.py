"""Coordinate-wise best-response refinement."""

import random
from dataclasses import dataclass

import numpy as np


@dataclass
class Incumbent:
    geometry: np.ndarray
    reward: float


def refine(best, evaluate_trial, *, step_nm, radius_steps, budget):
    """Refine the incumbent in place. Only admissible trials consume the budget."""
    for index in range(len(best.geometry)):
        base = np.rint(best.geometry / step_nm).astype(int) * step_nm
        offsets = list(range(-radius_steps, radius_steps + 1))
        random.shuffle(offsets)
        evaluations = 0
        for offset in offsets:
            trial = base.copy()
            trial[index] += offset * step_nm
            reward = evaluate_trial(best.geometry, trial)
            if reward is None:
                continue
            if reward > best.reward:
                best.geometry = trial
                best.reward = reward
            evaluations += 1
            if evaluations == budget:
                break
