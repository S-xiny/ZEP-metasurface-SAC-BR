"""Train SAC with periodic best-response refinement for ZEP design."""

import argparse
import json

import numpy as np

from env_core import EnvCore, LOWER, sample_initial_geometry
from SAC_ZEP import ReplayBuffer, SAC_ZEP


def train(evaluate_fdtd, steps, *, device="cuda"):
    if steps < 1:
        raise ValueError("steps must be positive")

    dimensions = len(LOWER)
    buffer = ReplayBuffer(dimensions)
    agent = SAC_ZEP(dimensions=dimensions, target_entropy=-4.0, device=device)
    env = EnvCore(sample_initial_geometry(), evaluate_fdtd, buffer)
    for step in range(steps):
        if step == 0:
            action = np.random.uniform(0, 1, dimensions).astype(np.float32)
        else:
            action = agent.sample_action(env.state)
            agent.update(buffer, step)
        env.step(action)
    return env.best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, required=True, help="Number of SAC interactions")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda", help="SAC network device")
    args = parser.parse_args()
    from zep_fdtd import evaluate_fdtd

    best = train(evaluate_fdtd, args.steps, device=args.device)
    result = None if best is None else {"geometry_nm": best.geometry.tolist(), "reward": float(best.reward)}
    print(json.dumps({"sac_steps": args.steps, "best": result}, allow_nan=False))


if __name__ == "__main__":
    main()
