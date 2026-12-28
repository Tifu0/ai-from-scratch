#!/usr/bin/env python3
"""Reproducible Stage 3 (ai_rnn) vs Stage 4 (ai_transformer) benchmark runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Scenario:
    task: str
    label: str
    binary: str  # "ai_rnn" or "ai_transformer"
    default_epochs: int
    base_args: Tuple[str, ...]


@dataclass(frozen=True)
class RunMetrics:
    params: int
    val_loss: float
    val_exact: float
    test_loss: float
    test_exact: float
    sec_per_epoch: float
    tok_per_sec: float


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario(
        task="reverse",
        label="ai_rnn (GRU+Bahdanau, h=64, e=32, TF=0.8)",
        binary="ai_rnn",
        default_epochs=25,
        base_args=(
            "--task",
            "reverse",
            "--mode",
            "seq2seq",
            "--cell",
            "gru",
            "--attention",
            "bahdanau",
            "--hidden",
            "64",
            "--embed-dim",
            "32",
            "--teacher-forcing",
            "0.8",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="reverse",
        label="ai_transformer ED (LN+Sin+GELU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "reverse",
            "--arch",
            "encoder_decoder",
            "--norm",
            "layernorm",
            "--pos",
            "sinusoidal",
            "--ffn",
            "gelu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="reverse",
        label="ai_transformer ED (RMS+Sin+SwiGLU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "reverse",
            "--arch",
            "encoder_decoder",
            "--norm",
            "rmsnorm",
            "--pos",
            "sinusoidal",
            "--ffn",
            "swiglu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="reverse",
        label="ai_transformer ED (RMS+RoPE+SwiGLU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "reverse",
            "--arch",
            "encoder_decoder",
            "--norm",
            "rmsnorm",
            "--pos",
            "rope",
            "--ffn",
            "swiglu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="reverse",
        label="ai_transformer DEC (LN+Sin+GELU, 2L, d=32, ff=64, h=4)*",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "reverse",
            "--arch",
            "decoder_only",
            "--norm",
            "layernorm",
            "--pos",
            "sinusoidal",
            "--ffn",
            "gelu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="sort",
        label="ai_rnn (GRU+Bahdanau, h=64, e=32, TF=0.8)",
        binary="ai_rnn",
        default_epochs=25,
        base_args=(
            "--task",
            "sort",
            "--mode",
            "seq2seq",
            "--cell",
            "gru",
            "--attention",
            "bahdanau",
            "--hidden",
            "64",
            "--embed-dim",
            "32",
            "--teacher-forcing",
            "0.8",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="sort",
        label="ai_transformer ED (LN+Sin+GELU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "sort",
            "--arch",
            "encoder_decoder",
            "--norm",
            "layernorm",
            "--pos",
            "sinusoidal",
            "--ffn",
            "gelu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="sort",
        label="ai_transformer ED (RMS+RoPE+SwiGLU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=25,
        base_args=(
            "--task",
            "sort",
            "--arch",
            "encoder_decoder",
            "--norm",
            "rmsnorm",
            "--pos",
            "rope",
            "--ffn",
            "swiglu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="add",
        label="ai_rnn (GRU+Bahdanau, h=64, e=32, TF=0.8)",
        binary="ai_rnn",
        default_epochs=30,
        base_args=(
            "--task",
            "add",
            "--mode",
            "seq2seq",
            "--cell",
            "gru",
            "--attention",
            "bahdanau",
            "--hidden",
            "64",
            "--embed-dim",
            "32",
            "--teacher-forcing",
            "0.8",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
    Scenario(
        task="add",
        label="ai_transformer ED (LN+Sin+GELU, 2L, d=32, ff=64, h=4)",
        binary="ai_transformer",
        default_epochs=30,
        base_args=(
            "--task",
            "add",
            "--arch",
            "encoder_decoder",
            "--norm",
            "layernorm",
            "--pos",
            "sinusoidal",
            "--ffn",
            "gelu",
            "--layers",
            "2",
            "--heads",
            "4",
            "--d-model",
            "32",
            "--d-ff",
            "64",
            "--batch-size",
            "32",
            "--lr",
            "0.008",
        ),
    ),
)

_PARAMS_RE = re.compile(r"\bparams=(\d+)\b")
_EPOCH_RE = re.compile(
    r"^Epoch\s+\d+\s+\|.*?\bval_loss=([0-9eE+\-.]+)\s+\|\s+val_exact=([0-9eE+\-.]+)"
    r".*?\|\s+([0-9eE+\-.]+)\s+tok/s\s+\|\s+([0-9eE+\-.]+)s\s*$"
)
_TEST_RE = re.compile(r"^Test\s+\|\s+loss=([0-9eE+\-.]+)\s+\|\s+exact=([0-9eE+\-.]+)\s*$")


def parse_seeds(raw: str) -> List[int]:
    seeds: List[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise argparse.ArgumentTypeError(f"Empty seed entry in '{raw}'")
        try:
            value = int(token, 10)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid seed '{token}' (expected uint32)") from exc
        if value < 0 or value > 0xFFFFFFFF:
            raise argparse.ArgumentTypeError(f"Seed {value} out of uint32 range [0, 4294967295]")
        seeds.append(value)
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    return seeds


def parse_tasks(raw: str) -> List[str]:
    valid = {"reverse", "sort", "add"}
    tasks: List[str] = []
    for part in raw.split(","):
        token = part.strip()
        if token not in valid:
            raise argparse.ArgumentTypeError(
                f"Invalid task '{token}' (expected subset of reverse,sort,add)"
            )
        if token not in tasks:
            tasks.append(token)
    if not tasks:
        raise argparse.ArgumentTypeError("At least one task is required")
    return tasks


def resolve_binary(bin_dir: Path, name: str, cmake_subdir: str) -> Path:
    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name, f"{name}.exe"]
    candidates: List[Path] = []
    for exe in exe_names:
        candidates.append(bin_dir / exe)
        candidates.append(bin_dir / cmake_subdir / exe)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate '{name}' binary; searched: {searched}")


def build_command(
    exe_path: Path,
    scenario: Scenario,
    seed: int,
    epochs_override: Optional[int],
    matched_recipe: bool,
) -> List[str]:
    epochs = epochs_override if epochs_override is not None else scenario.default_epochs
    args = [str(exe_path), *scenario.base_args, "--epochs", str(epochs), "--seed", str(seed)]
    if scenario.binary == "ai_rnn":
        clip = "1.0" if matched_recipe else "5.0"
        args.extend(["--clip-norm", clip])
    else:
        if matched_recipe:
            args.extend(["--weight-decay", "0.0", "--clip-norm", "1.0", "--warmup-steps", "0"])
        else:
            args.extend(["--weight-decay", "0.01", "--clip-norm", "1.0"])
    return args


def parse_output(stdout: str, cmd: Sequence[str]) -> RunMetrics:
    params: Optional[int] = None
    last_val_loss: Optional[float] = None
    last_val_exact: Optional[float] = None
    test_loss: Optional[float] = None
    test_exact: Optional[float] = None
    epoch_seconds: List[float] = []
    tok_per_sec_samples: List[float] = []

    for line in stdout.splitlines():
        if params is None:
            m_params = _PARAMS_RE.search(line)
            if m_params:
                params = int(m_params.group(1), 10)

        m_epoch = _EPOCH_RE.match(line.strip())
        if m_epoch:
            last_val_loss = float(m_epoch.group(1))
            last_val_exact = float(m_epoch.group(2))
            tok_per_sec_samples.append(float(m_epoch.group(3)))
            epoch_seconds.append(float(m_epoch.group(4)))
            continue

        m_test = _TEST_RE.match(line.strip())
        if m_test:
            test_loss = float(m_test.group(1))
            test_exact = float(m_test.group(2))

    if (
        params is None
        or last_val_loss is None
        or last_val_exact is None
        or test_loss is None
        or test_exact is None
        or not epoch_seconds
        or not tok_per_sec_samples
    ):
        raise RuntimeError(
            f"Failed to parse benchmark output for command: {' '.join(cmd)}\n--- stdout ---\n{stdout}"
        )

    return RunMetrics(
        params=params,
        val_loss=last_val_loss,
        val_exact=last_val_exact,
        test_loss=test_loss,
        test_exact=test_exact,
        sec_per_epoch=statistics.median(epoch_seconds),
        tok_per_sec=statistics.median(tok_per_sec_samples),
    )


def format_scalar(values: Sequence[float], fmt: str, scale: float = 1.0, suffix: str = "") -> str:
    scaled = [v * scale for v in values]
    if len(scaled) == 1:
        return f"{scaled[0]:{fmt}}{suffix}"
    mean_v = statistics.mean(scaled)
    std_v = statistics.stdev(scaled) if len(scaled) > 1 else 0.0
    if not math.isfinite(std_v):
        std_v = 0.0
    return f"{mean_v:{fmt}} ± {std_v:{fmt}}{suffix}"


def run_benchmark(args: argparse.Namespace) -> int:
    bin_dir = Path(args.bin_dir).resolve()
    bins: Dict[str, Path] = {
        "ai_rnn": resolve_binary(bin_dir, "ai_rnn", "models/03_rnn_attention"),
        "ai_transformer": resolve_binary(bin_dir, "ai_transformer", "models/04_transformer"),
    }

    env = os.environ.copy()
    omp_label = "inherited"
    if args.omp_num_threads is not None:
        env["OMP_NUM_THREADS"] = str(args.omp_num_threads)
        omp_label = str(args.omp_num_threads)
    elif "OMP_NUM_THREADS" in env:
        omp_label = env["OMP_NUM_THREADS"]

    selected_tasks = set(args.tasks)
    selected = [s for s in SCENARIOS if s.task in selected_tasks]

    print("### Stage 3 (`ai_rnn`) vs Stage 4 (`ai_transformer`) Benchmark")
    print()
    print(f"- `ai_rnn`: `{bins['ai_rnn']}`")
    print(f"- `ai_transformer`: `{bins['ai_transformer']}`")
    print(f"- `seeds`: `{','.join(str(s) for s in args.seeds)}`")
    print(f"- `OMP_NUM_THREADS`: `{omp_label}`")
    print(f"- `epochs`: `{'default (25 rev/sort, 30 add)' if args.epochs is None else args.epochs}`")
    if args.matched_recipe:
        print(
            "- `recipe`: **matched-recipe** (`lr=0.008`, `batch_size=32`, `wd=0.0`, `clip=1.0`; "
            "note: `ai_rnn` has no CLI scheduler flag and keeps constant LR, whereas "
            "`ai_transformer` uses `WarmupCosineLR --warmup-steps 0`, i.e. pure cosine decay)"
        )
    else:
        print(
            "- `recipe`: **stage-default** (`ai_rnn`: constant LR, `wd=0.0`, `clip=5.0` vs "
            "`ai_transformer`: `WarmupCosineLR` with 10% warmup, `wd=0.01`, `clip=1.0`; "
            "pass `--matched-recipe` to equalize controllable hyperparameters)"
        )
    print()
    print("#### Exact Commands")
    print()
    for scenario in selected:
        sample_cmd = build_command(
            bins[scenario.binary], scenario, args.seeds[0], args.epochs, args.matched_recipe
        )
        print(f"- `{scenario.task}` / {scenario.label}:")
        print(f"  `{' '.join(sample_cmd)}`")
    print()

    rows: List[Tuple[Scenario, List[RunMetrics]]] = []
    for scenario in selected:
        metrics_per_seed: List[RunMetrics] = []
        for seed in args.seeds:
            cmd = build_command(
                bins[scenario.binary], scenario, seed, args.epochs, args.matched_recipe
            )
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
                    f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
                )
            metrics_per_seed.append(parse_output(proc.stdout, cmd))
        rows.append((scenario, metrics_per_seed))

    multi = len(args.seeds) > 1
    agg_note = "mean ± sample std across seeds" if multi else f"seed={args.seeds[0]}"
    print(f"#### Results ({agg_note})")
    print()
    print(
        "| Task | Model / Config | Params | `val_loss` | `val_exact` | `test_loss` | `test_exact` | `s/ep` | `tok/s` |"
    )
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for scenario, metrics_list in rows:
        params = metrics_list[0].params
        val_loss = format_scalar([m.val_loss for m in metrics_list], ".4f")
        val_exact = format_scalar([m.val_exact for m in metrics_list], ".2f", scale=100.0, suffix="%")
        test_loss = format_scalar([m.test_loss for m in metrics_list], ".4f")
        test_exact = format_scalar(
            [m.test_exact for m in metrics_list], ".2f", scale=100.0, suffix="%"
        )
        sec_ep = format_scalar([m.sec_per_epoch for m in metrics_list], ".3f", suffix=" s")
        tok_s = format_scalar([m.tok_per_sec for m in metrics_list], ",.0f")
        print(
            f"| `{scenario.task}` | {scenario.label} | `{params:,}` | `{val_loss}` | "
            f"`{val_exact}` | `{test_loss}` | `{test_exact}` | `{sec_ep}` | `{tok_s}` |"
        )
    print()
    print(
        "- `s/ep` reports the median full-epoch wall-clock duration (including validation) across "
        "all epochs of a run; `tok/s` reports the median train-only active tokens/s printed by "
        "each binary."
    )
    print(
        "- `*` `ai_transformer` `decoder_only` computes causal cross-entropy over packed "
        "`src + <eos> + <bos> + tgt + <eos>`, so random source digits impose an irreducible loss "
        "floor (~0.9) even at high greedy exact-match."
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run controlled Stage 3 (ai_rnn) vs Stage 4 (ai_transformer) benchmarks."
    )
    parser.add_argument(
        "--bin-dir",
        required=True,
        help=(
            "Directory containing Release binaries (either flat directory with ai_rnn and "
            "ai_transformer, or a CMake build root containing models/03_rnn_attention and "
            "models/04_transformer)."
        ),
    )
    parser.add_argument(
        "--seeds",
        type=parse_seeds,
        default=parse_seeds("42"),
        help="Comma-separated uint32 seeds (e.g. 42 or 42,123,7). Default: 42.",
    )
    parser.add_argument(
        "--omp-num-threads",
        type=int,
        default=None,
        help="Optional OMP_NUM_THREADS override passed to benchmark subprocesses (must be >= 1).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override applied to all scenarios (must be >= 1).",
    )
    parser.add_argument(
        "--tasks",
        type=parse_tasks,
        default=parse_tasks("reverse,sort,add"),
        help="Comma-separated subset of reverse,sort,add. Default: reverse,sort,add.",
    )
    parser.add_argument(
        "--matched-recipe",
        action="store_true",
        help=(
            "Equalize controllable training hyperparameters across Stage 3 and Stage 4 "
            "(lr=0.008, batch_size=32, clip_norm=1.0, weight_decay=0.0, warmup_steps=0)."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.omp_num_threads is not None and args.omp_num_threads < 1:
        parser.error("--omp-num-threads must be >= 1")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be >= 1")
    try:
        return run_benchmark(args)
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
