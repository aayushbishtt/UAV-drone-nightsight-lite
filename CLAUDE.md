# NightSight-Lite

Read `docs/PROJECT_BRIEF.md` before starting any task. It has the goals, decisions made so far and open decisions.

## Working rules

- Never run git commands that change history or the remote (commit, push, merge, rebase, tag). Only change files, then explain the git/GitHub steps for me to run myself — I'm learning git.
- Development machine: MacBook Air M4 (Apple Silicon, no CUDA). Training runs on the Ruche SLURM cluster (CUDA GPUs), so training code must run on CUDA and on CPU/MPS for tiny smoke tests. Put job scripts in `slurm/` and explain each `#SBATCH` line when you write one.
- Every new module gets a unit test; every training stage gets a "tiny overfit" smoke test that runs in under a minute on the Mac.
- Benchmarks: report median and spread over repeated runs; record machine, runtime version and thread count with every number.
