"""Unit-cell geometry and the SAC–BR optimization cycle."""

from functools import partial
import random

import numpy as np

from best_response import Incumbent, refine


LOWER = np.array([30, 40, 40, 80, 40, 40, 30, 40, 40, 30])
UPPER = np.array([160, 100, 80, 340, 100, 100, 150, 340, 100, 100])


def admissible(geometry):
    return (
        geometry.shape == LOWER.shape
        and np.all((LOWER <= geometry) & (geometry <= UPPER))
        and geometry[0] + geometry[3] <= 370
        and geometry[6] + geometry[7] <= 340
        and geometry[[1, 4, 5, 8, 9]].sum() <= 370
    )


def normalize(geometry):
    return (2 * (geometry - LOWER) / (UPPER - LOWER) - 1).astype(np.float32)


def sample_initial_geometry():
    lower = (LOWER + 3) // 4
    upper = UPPER // 4
    while True:
        values = []
        for index, (lo, hi) in enumerate(zip(lower, upper)):
            if index == 3:
                hi = min(hi, (370 - values[0]) // 4)
            elif index == 7:
                hi = min(hi, (340 - values[6]) // 4)
            values.append(4 * random.randint(int(lo), int(hi)))
        geometry = np.asarray(values)
        if admissible(geometry):
            return geometry


class EnvCore:
    def __init__(self, initial_geometry, evaluate_fdtd, replay_buffer):
        """evaluate_fdtd(geometry_nm, stage) calls the FDTD module for a scalar reward."""
        geometry = np.asarray(initial_geometry)
        if not admissible(geometry):
            raise ValueError("Initial geometry violates the unit-cell constraints.")
        self.state = normalize(geometry)
        self.evaluate_fdtd = evaluate_fdtd
        self.replay_buffer = replay_buffer
        self.best = None
        self.sac_steps = 0

    def step(self, action):
        action = np.asarray(action)
        if action.shape != LOWER.shape or not np.all((action >= -1) & (action <= 1)):
            raise ValueError("Expected ten normalized SAC action components in [-1, 1].")
        dimensions = LOWER + (action + 1) * (UPPER - LOWER) / 2
        trial = np.rint(dimensions / 4).astype(int) * 4
        if admissible(trial):
            reward = self.evaluate_fdtd(trial, "SAC")
            next_state = normalize(trial)
            if self.best is None or reward > self.best.reward:
                self.best = Incumbent(trial, reward)
        else:
            reward = -1.0
            next_state = normalize(np.zeros_like(LOWER))

        self.replay_buffer.add(self.state, action, reward, next_state, False)
        self.state = next_state
        self.sac_steps += 1
        if self.sac_steps % 200 == 0 and self.best is not None:
            self.best_response()

    def best_response(self):
        for stage, step_nm, radius_steps, budget in (("BR4", 4, 5, 4), ("BR1", 1, 1, 1)):
            refine(
                self.best, partial(self._br_trial, stage),
                step_nm=step_nm, radius_steps=radius_steps, budget=budget,
            )
        self.state = normalize(self.best.geometry)

    def _br_trial(self, stage, current, trial):
        valid = admissible(trial)
        reward = self.evaluate_fdtd(trial, stage) if valid else -1.0
        trial_state = normalize(trial)
        self.replay_buffer.add(normalize(current), trial_state, reward, trial_state, False)
        return reward if valid else None
