# ZEP-metasurface-SAC-BR

This repository contains the optimization code accompanying *Achieving Zero-Eigenvalue Exceptional Points in Non-Hermitian Metasurfaces via Reinforcement Learning*.

| File or directory | Description |
|---|---|
| `train.py` | Training loop for soft actor-critic (SAC) with best-response (BR) refinement. |
| `SAC_ZEP.py` | SAC implementation, including the actor, critics, and replay buffer. |
| `env_core.py` | Optimization environment, including the unit-cell geometry constraints and the interface to the optical simulation. |
| `best_response.py` | Local refinement of the unit-cell geometry. |
| `data/` | Simulated reflection spectra of the optimized zero-eigenvalue exceptional point (ZEP) metasurface reported in the manuscript. |
