# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is
Individual graded lab "LAB 17 · Từ một GPU đến một cụm" (AI20K, Day17). Docs are in Vietnamese. Three parts, each feeding numbers into the next:
- **S1** (GPU required: Colab/Kaggle/local): profile & optimise a CIFAR train/infer pipeline → `results/s1.json` (`X_gpu_img_s`, `p95_ms`, `T_cold_s`).
- **S2** (laptop, CPU only): threads vs processes vs async matrix, Amdahl scaling, sharding, queue-based autoscaler → `results/s2.json`.
- **S3**: student's own scaling design in `submission/s3/` (design.yaml, DESIGN.*, 2–4 manifests) citing S1/S2 numbers.

Read order for context: README.md → RULES.md → CHECKPOINTS.md (CP1–CP5) → RUBRIC.md → SUBMISSION.md; per-part hints in `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`.

## Hard rules (violations = 0 for the whole lab)
- **Never edit files listed in `FROZEN.sha256`**, nor `run.py`, `src/cli.py`, `src/console.py`, nor `FROZEN.sha256` itself. Verify with `shasum -a 256 -c FROZEN.sha256`.
- Editable code only: `lab/s1/pipeline.py` (keep function names/contract in its docstring), `lab/s2/executors.py`, `lab/s2/demo_spawn.py` (keep `spawn` start method), `lab/s2/shard.py`, and only `policy_queue` in `lab/s2/policy.py` (keep `policy_cpu` as reference). Student artifacts go in `submission/` and `report/individual/`.
- **Never hand-edit or fabricate anything in `results/`** — all JSON there is produced by `run.py` commands.
- Per RULES.md, AI must NOT write `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.*`, or the individual report, and must not rewrite `submission/s2/predictions.yaml` after measurements. AI help is limited to concepts, reading errors, and code suggestions the student verifies.
- `predictions.yaml` must be committed **before** `python run.py s2 matrix`.
- `policy_queue` must not be hard-coded to the public trace/seed (graded on hidden seeds).
- Files must stay LF line endings (`.gitattributes`) so hashes match.

## Commands (always run from repo root)
```bash
python run.py --help
python run.py check env | check local      # GPU env / laptop (Python ≥3.11, spawn, IO port)
python run.py s1 data                      # builds data/cifar10k.npz
python run.py s1 profile --tag <t>
python run.py s1 bench --tag <t> [--dev] [--only train|infer]   # --dev = non-GPU, not graded
python run.py s1 report | s1 export --tag <best>
python run.py s2 spawn | matrix [--n N] | scale --w w1 --mode processes --ns 1,2,4,8
python run.py s2 shard [--n 4] | autoscale --policy cpu|queue [--live] [--seed S] | export
python run.py s3 check
python run.py status | grade               # grade = public script-score estimate
```

Laptop deps: `pip install -r requirements.txt` (numpy, PyYAML). S1 additionally needs torch/torchvision (preinstalled on Colab; see `notebooks/s1_colab.ipynb`, `docs/setup.md`).

Tests (unittest, no GPU needed):
```bash
python -m unittest tests.test_starter_contracts
python -m unittest tests.test_starter_contracts.MatrixWorkersTests.test_matrix_uses_the_predicted_count
```

## Architecture
- `run.py` → `src/cli.py` (argparse; `cmd_check/cmd_s1/cmd_s2/cmd_s3/status/grade`) → lazy-imports `lab.*`. `src/console.py` = colours/bars/tables.
- `lab/common.py`: paths (`ROOT`, `RESULTS`, `SUBMISSION`, `FIXTURES`), JSON I/O, device `fingerprint()`, and `student_seed()` derived from `submission/student.txt` (one line, MSSV) — seeds everything.
- S1: `lab/s1/bench.py` (frozen harness) drives the student's `pipeline.py` (dataset, `build_model`, loaders, `train_one_epoch`, `prepare_for_inference`, `infer_step`); records img/s, p50/p95, cold start, prediction agreement (≥98% vs reference) into `results/s1/bench_<tag>.json`.
- S2: `workloads.py` defines W1 (pure Python/GIL-bound), W2 (C lib releasing GIL), W3 (remote IO to the `iosrv.py` local server); `measure.py` times them through the student's `executors.py` (`run_sequential/threads/processes/async`). `distdata.py` runs `shard.py` across spawned processes (no loss/dup, imbalance ≤ 1.25). `sim.py` replays `trace.py` traffic against `policy.py` policies (worker cold start from `results/s1.json`, falling back to `fixtures/s1_example.json`); `cluster.py` is the `--live` real-worker version.
- S3: `lab/s3/check.py` validates `submission/s3/` consistency against `results/s1.json`/`s2.json`. Templates in `templates/`.
- `grader/`: `evaluate.py`, `thresholds.py` (`GPU_THRESHOLDS_CALIBRATED=False` → S1 speed-up targets are provisional), `reference_costs.json` (policy cost baseline).
- `guide/` is a standalone offline HTML guide (open `guide/index.html` locally); not part of the grading path.
- The starter intentionally contains bugs/TODOs (e.g. `run_async`, `policy_queue` raise `NotImplementedError`); failing S2 measurements before fixing them is expected.
