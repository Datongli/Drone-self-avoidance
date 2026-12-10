# -*- coding: utf-8 -*-
"""
统一评估器（返修 step3 交付物）

设计目标
--------
1. 与 test/test.py:71-137 的调用契约逐行等价，保证与历史 results.csv 同源可比；
2. 多进程并行，把"10 runs x 100 episodes x 10 UAVs"压到可接受墙钟时间；
3. 输出 CSV 与 results.csv 完全同构，可被 revision/make_tables.py 直接读取；
4. 把历史实现里几处隐性行为显式参数化（种子模式、推理期难度 xi），便于补对照实验。

与 test/test.py 的等价性
------------------------
- states 是 list[dict]，按 uavState / sensorData 组批；
- take_action(batchInput, deterministic=True)（SAC 系）或 take_action(batchInput)[0]（DDPG）；
- 逐架 env.step((action, uav.uavID))；
- 按 uav.information 统计 {1 成功, 2 碰撞, 3 电量空, 5 超步}。

用法
----
    python tools/eval_suite.py --model SAC --ckpt SAC_only_mean_good.pt \
        --levels 5 --runs 10 --episodes 100 --workers 8 --device cpu

    # 快速冒烟
    python tools/eval_suite.py --model SAC --ckpt SAC_only_mean_good.pt \
        --levels 5 --runs 2 --episodes 3 --workers 2
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from ast import literal_eval
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PKG = REPO_ROOT / "environment-gym-refactor"
for _p in (str(REPO_ROOT), str(ENV_PKG)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# 模型名 -> (模块, 类名)。惰性导入，避免 global_mappings 一次性实例化 9 个算法。
MODEL_REGISTRY = {
    "SAC": ("navigation.SAC", "MTransSAC"),
    "withQ2": ("navigation.differentQ", "MTransSACWithQ2"),
    "SACWithQ2": ("navigation.differentQ", "MTransSACWithQ2"),
    "SACWithoutGate": ("navigation.SACwithoutGate", "MTransSACWithoutGate"),
    "SACWithoutTransformerAndGate": (
        "navigation.SACwithoutTransformerAndGate",
        "MTransSACWithoutTransformerAndGate",
    ),
    "PointTransSAC": ("navigation.baselinePointTransSAC", "MHSASAC"),
    "SetTransSAC": ("navigation.baselineSetTransSAC", "SetTransSAC"),
    "DPRL": ("navigation.baselineDPRL", "DPRLSAC"),
    "DDPG": ("navigation.DDPG", "DDPG"),
    "VanillaSAC": ("navigation.baselineVanillaSAC", "VanillaSAC"),
    "DPRLTD3": ("navigation.baselineDPRLTD3", "DPRLTD3"),
}

# 与 common/global_mappings.py 的 DDPG_ALGORITHM 保持一致
DDPG_ALGORITHMS = {"DDPG"}

# UAVInfo: SUCCESS=1, COLLISION=2, POWER_EMPTY=3, STEP_OVER=5
STATUS_KEYS = ("Success", "Collision", "PowerEmpty", "StepOver")
STATUS_IDX = {"Success": 1, "Collision": 2, "PowerEmpty": 3, "StepOver": 5}


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
def parse_overrides(items: list[str]) -> dict:
    """把 ["env.length=100", "env.reward.wTarget=0.5"] 解析成嵌套 dict。"""
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError("--env-override 需要 KEY=VALUE 形式：%r" % item)
        key, _, raw = item.partition("=")
        key = key.strip().strip(".")
        if not key:
            raise ValueError("--env-override 的键为空：%r" % item)
        try:
            value = literal_eval(raw.strip())
        except (ValueError, SyntaxError):
            value = raw.strip()
        out[key] = value
    return out


def build_cfg(cfg_dir: Path, device: str, overrides: dict | None = None):
    """复刻 hydra 的 defaults 合并：test.yaml + env.yaml + uav.yaml。

    overrides 用来在不动 yaml 的前提下复刻历史协议，例如场地 100x100
    （results.csv 全部历史数据跑在 100x100，而当前 yaml 是 200x200）。
    """
    from omegaconf import OmegaConf

    parts = [
        OmegaConf.load(str(cfg_dir / "test.yaml")),
        OmegaConf.load(str(cfg_dir / "env.yaml")),
        OmegaConf.load(str(cfg_dir / "uav.yaml")),
    ]
    cfg = OmegaConf.merge(*parts)
    cfg.mode = "test"
    cfg.renderMode = None  # 红线：否则 test/test.py:135 的 plt.pause(3600) 会挂死
    cfg.device = device
    for dotted, value in (overrides or {}).items():
        OmegaConf.update(cfg, dotted, value, force_add=True)
    return cfg


def build_algorithm(model_name: str, cfg):
    import importlib

    if model_name not in MODEL_REGISTRY:
        raise KeyError(
            "未知模型 %r，可选：%s" % (model_name, ", ".join(sorted(MODEL_REGISTRY)))
        )
    module_name, class_name = MODEL_REGISTRY[model_name]
    module = importlib.import_module(module_name)
    return getattr(module, class_name)(cfg)


# --------------------------------------------------------------------------- #
# 权重加载（严格版）
# --------------------------------------------------------------------------- #
def load_checkpoint_strict(path: Path, algorithm, device: str) -> dict:
    """
    main/tools.py:175 的 load_checkPoint 会把 load_state_dict 的异常静默吞掉，
    加载失败也只打印一行，无法用于验收。这里做严格加载并回报实际加载的张量数。
    """
    import torch

    if not Path(path).exists():
        raise FileNotFoundError("checkpoint 不存在：%s" % path)
    state_all = torch.load(str(path), map_location="cpu", weights_only=False)
    nav_state = state_all.get("navigartionAlgorithm", {})
    if not nav_state:
        raise RuntimeError("checkpoint 中没有 navigartionAlgorithm 字段：%s" % path)

    info = {"path": str(path), "episode": state_all.get("episode", 0), "modules": {}}
    for name in ("actor", "critic", "targetCritic"):
        target = getattr(algorithm, name, None)
        saved = nav_state.get(name)
        if target is None or saved is None:
            raise RuntimeError("checkpoint 缺少模块 %s（或算法对象无该属性）" % name)
        target.load_state_dict(saved, strict=True)  # 不匹配直接抛异常
        info["modules"][name] = len(saved)

    for name in ("logAlpha", "difficultyLevel", "updateInterval"):
        if name in nav_state and nav_state[name] is not None:
            value = nav_state[name]
            if name == "logAlpha" and hasattr(value, "detach"):
                value = value.detach().clone()
            setattr(algorithm, name, value)
            info[name] = value if isinstance(value, (int, float)) else "tensor"

    algorithm.actor.eval()
    algorithm.critic.eval()
    algorithm.targetCritic.eval()
    return info


def apply_difficulty_mode(algorithm, mode: str, level: int, xi: float | None) -> float:
    """
    推理期难度 xi = difficultyLevel / maxLevel，而 _get_normalized_difficulty 读的是
    顶层 cfg 的 maxLevel（不存在，恒取 10）。历史评测加载 checkpoint 后
    difficultyLevel 恒为 10，即 xi 恒等于 1.0，与环境难度无关。

    mode:
      ckpt  —— 保留 checkpoint 里的 difficultyLevel（历史口径）
      env   —— 令 xi = level/10，让策略看到的难度等于评测难度
      fixed —— 令 xi = 调用方给定值
    """
    max_level = 10  # 与 SAC.py:603 的 getattr(self.cfg, "maxLevel", 10) 一致
    if mode == "ckpt":
        pass
    elif mode == "env":
        algorithm.difficultyLevel = level
    elif mode == "fixed":
        if xi is None:
            raise ValueError("--difficulty-mode fixed 需要同时给 --xi")
        algorithm.difficultyLevel = xi * max_level
    else:
        raise ValueError("未知 --difficulty-mode：%s" % mode)
    return float(min(algorithm.difficultyLevel / max_level, 1.0))


# --------------------------------------------------------------------------- #
# 单个 run
# --------------------------------------------------------------------------- #
def run_one(task: dict) -> dict:
    import numpy as np
    import torch

    torch.set_num_threads(1)
    started = time.time()
    result = {
        "model": task["model"],
        "level": task["level"],
        "run": task["run"],
        "episodes": task["episodes"],
        "uavs": task["uavs"],
        "ok": False,
        "counts": {k: 0 for k in STATUS_KEYS},
        "xi_used": None,
        "secs": None,
        "error": None,
    }
    try:
        cfg = build_cfg(
            Path(task["cfg_dir"]), task["device"], task.get("env_overrides") or {}
        )
        algorithm = build_algorithm(task["model"], cfg)
        ckpt_info = load_checkpoint_strict(
            Path(task["ckpt_path"]), algorithm, task["device"]
        )
        xi_used = apply_difficulty_mode(
            algorithm, task["difficulty_mode"], task["level"], task["xi"]
        )
        result["xi_used"] = xi_used
        result["ckpt_episode"] = ckpt_info["episode"]

        import gymnasium
        import environment_gym_refactor  # noqa: F401  注册 UavAvoid-SAC / UavAvoid-DDPG

        env_id = "UavAvoid-DDPG" if task["model"] in DDPG_ALGORITHMS else "UavAvoid-SAC"
        env = gymnasium.make(env_id, cfg=cfg, disable_env_checker=True)
        env.unwrapped.uavNums = int(task["uavs"])
        env.unwrapped.level = int(task["level"])

        is_ddpg = task["model"] in DDPG_ALGORITHMS
        counts = result["counts"]

        with torch.no_grad():
            for episode in range(int(task["episodes"])):
                if task["seed_mode"] == "legacy":
                    seed = None  # 复刻 test/test.py:64（testEpisodes>1 时恒 None）
                else:
                    seed = int(task["seed_base"]) + int(task["run"]) * 10000 + episode

                states, _ = env.reset(seed=seed)
                done_count = 0
                while done_count < int(task["uavs"]):
                    active = [u for u in env.unwrapped.uavs if not u.done]
                    if not active:
                        break
                    batch = {key: [] for key in states[0].keys()}
                    for uav in active:
                        one = states[uav.uavID]
                        for key in batch:
                            batch[key].append(one[key])
                    batch_input = {key: np.stack(batch[key]) for key in batch}

                    if is_ddpg:
                        actions = algorithm.take_action(batch_input)[0]
                    else:
                        actions, _ = algorithm.take_action(
                            batch_input, deterministic=True
                        )

                    for i, uav in enumerate(active):
                        next_states, _, _, _, _ = env.step((actions[i], uav.uavID))
                        states[uav.uavID] = next_states
                    done_count = sum(1 for u in env.unwrapped.uavs if u.done)

                for uav in env.unwrapped.uavs:
                    for key, code in STATUS_IDX.items():
                        if int(uav.information) == code:
                            counts[key] += 1

        total = sum(counts.values())
        expected = int(task["episodes"]) * int(task["uavs"])
        if total != expected:
            raise RuntimeError("结局计数 %d 与期望 %d 不符" % (total, expected))
        result["ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["error"] = "%s: %s" % (type(exc).__name__, exc)
        result["traceback"] = traceback.format_exc()[-2000:]
    result["secs"] = round(time.time() - started, 2)
    return result


# --------------------------------------------------------------------------- #
# 汇聚与落盘
# --------------------------------------------------------------------------- #
def _pstdev(values):
    n = len(values)
    if n == 0:
        return 0.0
    mean = sum(values) / n
    return (sum((v - mean) ** 2 for v in values) / n) ** 0.5


def summarise(results: list[dict], model: str, level: int):
    rows = [r for r in results if r["model"] == model and r["level"] == level and r["ok"]]
    failed = [r for r in results if r["level"] == level and not r["ok"]]
    rows.sort(key=lambda r: r["run"])
    per_metric = {}
    for key in STATUS_KEYS:
        values = [float(r["counts"][key]) for r in rows]
        per_metric[key] = (
            sum(values) / len(values) if values else 0.0,
            _pstdev(values),
        )
    # ALR = PowerEmpty + StepOver，逐 run 先相加再统计（decisions.md S3）
    alr_values = [float(r["counts"]["PowerEmpty"] + r["counts"]["StepOver"]) for r in rows]
    alr = (sum(alr_values) / len(alr_values) if alr_values else 0.0, _pstdev(alr_values))
    return rows, failed, per_metric, alr


def write_csv(path: Path, results: list[dict], models: list[str], levels: list[int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Model", "EnvLevel", "Round", *STATUS_KEYS])
        for model in models:
            for level in levels:
                rows, _failed, per, alr = summarise(results, model, level)
                if not rows:
                    continue
                for index, r in enumerate(rows, start=1):
                    writer.writerow(
                        [model, level, r["run"], r["counts"]["Success"],
                         r["counts"]["Collision"], r["counts"]["PowerEmpty"],
                         r["counts"]["StepOver"]]
                    )
                cells = ["%.2f\u00b1%.2f" % per[k] for k in ("Success", "Collision")]
                cells.append("%.2f\u00b1%.2f" % alr)  # ALR 占 PowerEmpty 列
                cells.append("%.2f\u00b1%.2f" % per["StepOver"])
                writer.writerow(
                    [model, level, "Mean\u00b1Std"]
                    + ["[%s]" % c for c in cells]
                )
                writer.writerow([""] * 7)


def main() -> int:
    parser = argparse.ArgumentParser(description="统一评估器（step3）")
    parser.add_argument("--model", required=True, help="模型名，见 MODEL_REGISTRY")
    parser.add_argument("--ckpt", required=True, help="checkpoint 文件名或绝对路径")
    parser.add_argument("--levels", default="5", help="逗号分隔的难度，如 5,8,10,15,50")
    parser.add_argument("--runs", type=int, default=10, help="每个难度的独立 run 数")
    parser.add_argument("--episodes", type=int, default=100, help="每个 run 的 episode 数")
    parser.add_argument("--uavs", type=int, default=10, help="每个 episode 的 UAV 数")
    parser.add_argument("--workers", type=int, default=1, help="并行进程数")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda:0")
    parser.add_argument(
        "--seed-mode",
        default="legacy",
        choices=["legacy", "frozen"],
        help="legacy=复刻历史（seed 恒 None）；frozen=可复现种子",
    )
    parser.add_argument("--seed-base", type=int, default=100000)
    parser.add_argument(
        "--difficulty-mode", default="ckpt", choices=["ckpt", "env", "fixed"]
    )
    parser.add_argument("--xi", type=float, default=None)
    parser.add_argument("--out", default=None, help="输出 CSV 路径")
    parser.add_argument("--json", default=None, help="额外输出 JSON 汇总")
    parser.add_argument(
        "--env-override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="按 dotted key 覆盖配置，可重复，例如 --env-override env.length=100",
    )
    parser.add_argument("--cfg-dir", default=str(REPO_ROOT / "cfg"))
    parser.add_argument(
        "--ckpt-dir", default=str(REPO_ROOT / "checkPoint" / "save_checkPoint")
    )
    args = parser.parse_args()

    models = [args.model]
    levels = [int(x) for x in args.levels.split(",") if x.strip()]

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = Path(args.ckpt_dir) / args.ckpt

    env_overrides = parse_overrides(args.env_override)

    tasks = []
    for level in levels:
        for run in range(1, args.runs + 1):
            tasks.append(
                {
                    "model": args.model,
                    "level": level,
                    "run": run,
                    "episodes": args.episodes,
                    "uavs": args.uavs,
                    "workers": args.workers,
                    "device": args.device,
                    "seed_mode": args.seed_mode,
                    "seed_base": args.seed_base,
                    "difficulty_mode": args.difficulty_mode,
                    "xi": args.xi,
                    "cfg_dir": args.cfg_dir,
                    "ckpt_path": str(ckpt_path),
                    "env_overrides": env_overrides,
                }
            )

    print(
        "[eval_suite] model=%s level=%s runs=%d episodes=%d uavs=%d workers=%d "
        "device=%s seed=%s xi_mode=%s overrides=%s"
        % (args.model, levels, args.runs, args.episodes, args.uavs, args.workers,
           args.device, args.seed_mode, args.difficulty_mode, env_overrides or {})
    )
    started = time.time()

    # 直接构造 cfg 一次，提前暴露配置/权重问题（不参与计算）
    probe_cfg = build_cfg(Path(args.cfg_dir), args.device, env_overrides)
    probe_alg = build_algorithm(args.model, probe_cfg)
    probe_info = load_checkpoint_strict(ckpt_path, probe_alg, args.device)
    print("[eval_suite] checkpoint ok, episode=%s, tensors=%s"
          % (probe_info["episode"],
             {k: v for k, v in probe_info["modules"].items()}))

    if args.workers <= 1:
        results = []
        for task in tasks:
            one = run_one(task)
            if not one["ok"]:
                print("[eval_suite] run%d L%d 失败：%s" % (one["run"], one["level"], one["error"]))
            results.append(one)
            print("[eval_suite] L%d run%d %s %.1fs" % (
                one["level"], one["run"],
                "OK" if one["ok"] else "FAIL", one["secs"] or 0))
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.workers) as pool:
            results = []
            for one in pool.imap_unordered(run_one, tasks):
                results.append(one)
                print("[eval_suite] L%d run%d %s %.1fs (%d/%d)" % (
                    one["level"], one["run"],
                    "OK" if one["ok"] else "FAIL", one["secs"] or 0,
                    len(results), len(tasks)), flush=True)

    wall = round(time.time() - started, 2)
    failures = [r for r in results if not r["ok"]]
    for bad in failures:
        print("[eval_suite] 失败详情：%s" % bad["error"])
        if bad.get("traceback"):
            print(bad["traceback"])

    out_path = Path(args.out) if args.out else (
        REPO_ROOT / "revision" / "results" / (
            "eval_%s_L%s.csv" % (args.model, "-".join(str(x) for x in levels))
        )
    )
    write_csv(out_path, results, models, levels)

    report = {
        "model": args.model,
        "ckpt": str(ckpt_path),
        "ckpt_episode": probe_info["episode"],
        "levels": levels,
        "runs": args.runs,
        "episodes": args.episodes,
        "uavs": args.uavs,
        "workers": args.workers,
        "device": args.device,
        "seed_mode": args.seed_mode,
        "difficulty_mode": args.difficulty_mode,
        "env_overrides": env_overrides,
        "wall_seconds": wall,
        "failures": len(failures),
        "summary": {},
    }
    # 每 run 的样本数；百分比 = 计数 / 样本数 * 100。
    # 历史协议是 100 episodes x 10 UAVs = 1000，等价于除以 10；这里写成通用式，
    # 冒烟运行（样本数不是 1000）也能报出有意义的百分比。
    samples = max(int(args.episodes) * int(args.uavs), 1)
    scale = 100.0 / samples

    for level in levels:
        rows, failed, per, alr = summarise(results, args.model, level)
        report["summary"][str(level)] = {
            "runs_ok": len(rows),
            "runs_failed": len(failed),
            "xi_used": sorted({round(r["xi_used"], 4) for r in rows if r["xi_used"] is not None}),
            "samples_per_run": samples,
            "ASR": round(per["Success"][0] * scale, 2),
            "ASR_std": round(per["Success"][1] * scale, 2),
            "ACR": round(per["Collision"][0] * scale, 2),
            "ACR_std": round(per["Collision"][1] * scale, 2),
            "ALR": round(alr[0] * scale, 2),
            "ALR_std": round(alr[1] * scale, 2),
            "detail_counts": {
                k: [r["counts"][k] for r in rows] for k in STATUS_KEYS
            },
        }
        print("[eval_suite] L%d  ASR %.2f+-%.2f  ACR %.2f+-%.2f  ALR %.2f+-%.2f  (runs=%d)"
              % (level, report["summary"][str(level)]["ASR"],
                 report["summary"][str(level)]["ASR_std"],
                 report["summary"][str(level)]["ACR"],
                 report["summary"][str(level)]["ACR_std"],
                 report["summary"][str(level)]["ALR"],
                 report["summary"][str(level)]["ALR_std"], len(rows)))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("[eval_suite] csv -> %s" % out_path)
    print("[eval_suite] wall %.1f s, failures %d" % (wall, len(failures)))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
