# Drone-self-avoidance
这里是与我本地仓库所关联的部分

## Reproducing the results

This repository contains the Gymnasium simulation environment and all algorithms
reported in the paper. Trained weights (`checkPoint/`) and run logs (`outputs/`)
are **not** distributed; train a model first, then evaluate it.

### 1. Environment

```bash
pip install "gymnasium==0.29.1" "matplotlib==3.8.2" hydra-core omegaconf numpy tqdm wandb torch
pip install -r self_avoidance_gym_refactor/requirements_benchmark.txt   # only for the complexity benchmark
```

All commands below are run from `self_avoidance_gym_refactor/`.
The environment package is imported from `environment-gym-refactor/` by the scripts
themselves, so no `pip install -e` step is required.

### 2. Algorithms

The name passed to `navigationModel=` / `--model` is the registry key in
`common/global_mappings.py`.

| Registry name | Implementation | Role in the paper |
| --- | --- | --- |
| `SAC` | `navigation/SAC.py` | MTrans-SAC (proposed) |
| `PointTransSAC` | `navigation/baselinePointTransSAC.py` | baseline |
| `SetTransSAC` | `navigation/baselineSetTransSAC.py` | baseline |
| `DDPG` | `navigation/DDPG.py` | baseline |
| `DPRL` | `navigation/DPRL_legacy.py` (re-exported by `navigation/baselineDPRL.py`) | SAC + 1-D CNN baseline |
| `DPRLTD3` | `navigation/baselineDPRLTD3.py` | adapted DPRL (TD3 + privileged critic) |
| `VanillaSAC` | `navigation/baselineVanillaSAC.py` | vanilla SAC reference |
| `SACWithoutGate` | `navigation/SACwithoutGate.py` | ablation: w/o gating |
| `SACWithoutTransformerAndGate` | `navigation/SACwithoutTransformerAndGate.py` | ablation: w/o Transformer |
| `SACWithQ2` / `withQ2` | `navigation/differentQ.py` | ablation: heterogeneous second Q |

### 3. Training

```bash
python main/train.py navigationModel=SAC numEpisodes=10000 \
    wandb.checkPointDir=checkPoint/save_checkPoint/sac wandb.resumeFlag=False
```

The curriculum (`env.level` / `env.maxLevel` / `env.successRate`) advances automatically
and a `level_<n>.pt` snapshot is written at every promotion. The w/o CPE ablation is the
same command with `useCPE=False` and its own checkpoint directory.

### 4. Evaluation

`tools/eval_suite.py` is the single evaluator used for every table. It loads the
checkpoint strictly (a mismatched `state_dict` raises instead of being silently
skipped) and writes one CSV row per (model, level, run).

```bash
python tools/eval_suite.py --model SAC \
    --ckpt "<absolute path>/<your checkpoint>.pt" \
    --levels 5,8,10 --runs 10 --episodes 100 --uavs 10 \
    --seed-mode legacy --difficulty-mode ckpt \
    --env-override env.obstacleShape=box \
    --out results_sac.csv --json results_sac.json
```

`--ckpt` must be an absolute path (a relative name is resolved under `--ckpt-dir`).
`--seed-mode legacy` reproduces the historical protocol (no fixed seed per episode);
`--seed-mode frozen` uses a deterministic seed sequence for exact re-runs.
`--env-override` takes dotted keys and can be repeated.

### 5. Which command produces which table

| Table | Content | Key overrides |
| --- | --- | --- |
| Main comparison | box obstacles, `--levels 5,8,10` | `env.obstacleShape=box` |
| Generalization, 100 x 100 | `--levels 15` | `env.length=100 env.width=100 env.obstacleShape=box` |
| Generalization, 200 x 200 | `--levels 50` | `env.length=200 env.width=200 env.obstacleShape=box` |
| Ablation | `--model` in the ablation rows above, `--levels 5,8,10,15` | `env.obstacleShape=box` |
| Obstacle-geometry robustness | `--levels 5,8,10` | `env.obstacleShape=mixed` |
| Complexity / latency | `python benchmark_model_complexity.py --output benchmark_results.csv` | none |

### 6. Notes

- Reported numbers are `mean +- std` over 10 runs of 100 episodes with 10 UAVs each
  (1,000 UAV episodes per cell); `std` is the population standard deviation.
- `obstacleShape` defaults to `box` in `cfg/env.yaml`; `mixed` adds cylinders.
  The `box` path is bit-identical to the original implementation.
- Latency figures are hardware dependent; `benchmark_model_complexity.py` prints the
  device it measured on.
