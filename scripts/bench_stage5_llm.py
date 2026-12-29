#!/usr/bin/env python3
"""Reproducible Stage 5 (ai_llm) CPU benchmark runner: tokenize -> train -> generate."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class TokenizeMetrics:
    input_bytes: int
    vocab_size: int
    merges: int
    num_tokens: int
    bytes_per_token: float


@dataclass(frozen=True)
class TrainMetrics:
    params: int
    d_ff: int
    train_tokens: int
    val_tokens: int
    first_loss: float
    last_loss: float
    first_val_loss: Optional[float]
    last_val_loss: Optional[float]
    first_ppl: float
    last_ppl: float
    tok_per_sec_samples: List[float]


@dataclass(frozen=True)
class GenerateMetrics:
    prompt_tokens: int
    generated_tokens: int
    prefill_tok_per_sec: float
    decode_tok_per_sec: float
    stopped: str


_TOKENIZE_RE = re.compile(
    r"^Tokenized\s+\|\s+input_bytes=(\d+)\s+\|\s+vocab_size=(\d+)\s+\|\s+merges=(\d+)"
    r"\s+\|\s+num_tokens=(\d+)\s+\|\s+bytes_per_token=([0-9eE+\-.]+)"
)
_MODEL_RE = re.compile(
    r"^MiniLLM\s+\|\s+params=(\d+).*?\bd_ff=(\d+).*?\btrain_tokens=(\d+)\s+\|\s+val_tokens=(\d+)"
)
_STEP_RE = re.compile(
    r"^step=(\d+)/(\d+)\s+\|\s+loss=([0-9eE+\-.]+)\s+\|\s+val_loss=(n/a|[0-9eE+\-.]+)"
    r"\s+\|\s+ppl=([0-9eE+\-.]+)\s+\|\s+lr=([0-9eE+\-.]+)\s+\|\s+grad_norm=([0-9eE+\-.]+)"
    r"\s+\|\s+tok/s=([0-9eE+\-.]+)"
)
_GEN_STATS_RE = re.compile(
    r"^\[stats\]\s+prompt_tokens=(\d+)\s+\(([0-9eE+\-.]+)\s+tok/s\)"
    r"\s+\|\s+generated_tokens=(\d+)\s+\(([0-9eE+\-.]+)\s+tok/s\)"
    r"\s+\|\s+stopped=(\S+)\s*$"
)
_EIGEN_MACRO_RE = re.compile(
    r"^\s*#define\s+(EIGEN_(?:WORLD|MAJOR|MINOR|PATCH)_VERSION)\s+(\d+)\s*$"
)


def parse_uint32_seed(raw: str) -> int:
    try:
        value = int(raw, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid seed '{raw}' (expected uint32)") from exc
    if value < 0 or value > 0xFFFFFFFF:
        raise argparse.ArgumentTypeError(f"Seed {value} out of uint32 range [0, 4294967295]")
    return value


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


def generate_deterministic_corpus(path: Path, repeats: int = 12) -> None:
    subjects = (
        "a bright fox",
        "an old owl",
        "a tiny cat",
        "a calm deer",
        "a brave wolf",
        "a kind bear",
    )
    actions = (
        "read a book",
        "found a map",
        "crossed the brook",
        "built a fire",
        "sang a song",
        "kept a lamp",
    )
    places = (
        "in the village",
        "by the river",
        "near the pine",
        "on the hill",
        "under the moon",
        "at the gate",
    )
    parts: List[str] = []
    for idx in range(repeats):
        for s_idx, subject in enumerate(subjects):
            for a_idx, action in enumerate(actions):
                place = places[(s_idx + a_idx + idx) % len(places)]
                parts.append(f"Once upon a time {place}, {subject} {action}. ")
    path.write_text("".join(parts), encoding="utf-8")


def detect_cpu() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
    elif sys.platform == "darwin":
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return platform.processor() or platform.machine() or "unknown"


def find_cmake_cache(bin_dir: Path, exe_path: Path) -> Optional[Path]:
    for candidate_dir in (bin_dir, exe_path.parent, exe_path.parent.parent, exe_path.parent.parent.parent):
        cache = candidate_dir / "CMakeCache.txt"
        if cache.is_file():
            return cache
    return None


def read_cmake_cache_value(cache_path: Optional[Path], key: str) -> Optional[str]:
    if cache_path is None or not cache_path.is_file():
        return None
    prefix = f"{key}:"
    for line in cache_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix) and "=" in line:
            val = line.split("=", 1)[1].strip()
            if val:
                return val
    return None


def detect_compiler(cache_path: Optional[Path]) -> str:
    compiler = read_cmake_cache_value(cache_path, "CMAKE_CXX_COMPILER")
    if compiler:
        compiler_exe = shutil.which(compiler) or compiler
        if Path(compiler_exe).is_file():
            res = subprocess.run(
                [compiler_exe, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            first = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), "")
            if first:
                return first
            return compiler
    for fallback in ("c++", "g++", "clang++"):
        exe = shutil.which(fallback)
        if exe:
            res = subprocess.run(
                [exe, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            first = next((ln.strip() for ln in res.stdout.splitlines() if ln.strip()), "")
            if first:
                return first
    return "unknown"


def parse_eigen_macros(macros_path: Path) -> Optional[str]:
    if not macros_path.is_file():
        return None
    vals = {}
    for line in macros_path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _EIGEN_MACRO_RE.match(line)
        if match:
            vals[match.group(1)] = int(match.group(2), 10)
    if "EIGEN_WORLD_VERSION" in vals and "EIGEN_MAJOR_VERSION" in vals and "EIGEN_MINOR_VERSION" in vals:
        return f"{vals['EIGEN_WORLD_VERSION']}.{vals['EIGEN_MAJOR_VERSION']}.{vals['EIGEN_MINOR_VERSION']}"
    if "EIGEN_MAJOR_VERSION" in vals and "EIGEN_MINOR_VERSION" in vals and "EIGEN_PATCH_VERSION" in vals:
        return f"{vals['EIGEN_MAJOR_VERSION']}.{vals['EIGEN_MINOR_VERSION']}.{vals['EIGEN_PATCH_VERSION']}"
    return None


def detect_eigen_version(cache_path: Optional[Path]) -> str:
    candidate_roots: List[Path] = []
    if cache_path is not None:
        build_root = cache_path.parent
        candidate_roots.append(build_root / "_deps" / "eigen-src")
        for key in ("FETCHCONTENT_SOURCE_DIR_EIGEN", "eigen_SOURCE_DIR", "Eigen3_DIR"):
            val = read_cmake_cache_value(cache_path, key)
            if val:
                p = Path(val)
                candidate_roots.extend([p, p.parent, p.parent.parent])
    candidate_roots.extend(
        [
            Path("/usr/include/eigen3"),
            Path("/usr/local/include/eigen3"),
            Path("C:/Libraries/eigen"),
        ]
    )
    for root in candidate_roots:
        version = parse_eigen_macros(root / "Eigen" / "src" / "Core" / "util" / "Macros.h")
        if version:
            return version
    return "unknown"


def format_cmd(cmd: Sequence[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(list(cmd))
    return shlex.join(cmd)


def run_step(cmd: Sequence[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        list(cmd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def parse_tokenize_output(stdout: str, cmd: Sequence[str]) -> TokenizeMetrics:
    for line in stdout.splitlines():
        match = _TOKENIZE_RE.match(line.strip())
        if match:
            return TokenizeMetrics(
                input_bytes=int(match.group(1), 10),
                vocab_size=int(match.group(2), 10),
                merges=int(match.group(3), 10),
                num_tokens=int(match.group(4), 10),
                bytes_per_token=float(match.group(5)),
            )
    raise RuntimeError(
        f"Failed to parse tokenize output for command: {' '.join(cmd)}\n--- stdout ---\n{stdout}"
    )


def parse_train_output(stdout: str, cmd: Sequence[str]) -> TrainMetrics:
    params: Optional[int] = None
    d_ff: Optional[int] = None
    train_tokens: Optional[int] = None
    val_tokens: Optional[int] = None
    losses: List[float] = []
    val_losses: List[float] = []
    ppls: List[float] = []
    tps_samples: List[float] = []

    for line in stdout.splitlines():
        stripped = line.strip()
        if params is None:
            m_model = _MODEL_RE.match(stripped)
            if m_model:
                params = int(m_model.group(1), 10)
                d_ff = int(m_model.group(2), 10)
                train_tokens = int(m_model.group(3), 10)
                val_tokens = int(m_model.group(4), 10)
                continue
        m_step = _STEP_RE.match(stripped)
        if m_step:
            losses.append(float(m_step.group(3)))
            val_text = m_step.group(4)
            if val_text != "n/a":
                val_losses.append(float(val_text))
            ppls.append(float(m_step.group(5)))
            tps_samples.append(float(m_step.group(8)))

    if (
        params is None
        or d_ff is None
        or train_tokens is None
        or val_tokens is None
        or not losses
        or not ppls
        or not tps_samples
    ):
        raise RuntimeError(
            f"Failed to parse train output for command: {' '.join(cmd)}\n--- stdout ---\n{stdout}"
        )

    return TrainMetrics(
        params=params,
        d_ff=d_ff,
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        first_loss=losses[0],
        last_loss=losses[-1],
        first_val_loss=val_losses[0] if val_losses else None,
        last_val_loss=val_losses[-1] if val_losses else None,
        first_ppl=ppls[0],
        last_ppl=ppls[-1],
        tok_per_sec_samples=tps_samples,
    )


def parse_generate_stats(stderr: str, cmd: Sequence[str]) -> GenerateMetrics:
    for line in stderr.splitlines():
        match = _GEN_STATS_RE.match(line.strip())
        if match:
            return GenerateMetrics(
                prompt_tokens=int(match.group(1), 10),
                prefill_tok_per_sec=float(match.group(2)),
                generated_tokens=int(match.group(3), 10),
                decode_tok_per_sec=float(match.group(4)),
                stopped=match.group(5),
            )
    raise RuntimeError(
        f"Failed to parse generate stats for command: {' '.join(cmd)}\n--- stderr ---\n{stderr}"
    )


def execute_benchmark(args: argparse.Namespace, work_dir: Path) -> int:
    bin_dir = Path(args.bin_dir).resolve()
    ai_llm = resolve_binary(bin_dir, "ai_llm", "models/05_mini_llm")
    cache_path = find_cmake_cache(bin_dir, ai_llm)

    cpu_label = args.cpu or detect_cpu()
    compiler_label = args.compiler or detect_compiler(cache_path)
    eigen_label = args.eigen_version or detect_eigen_version(cache_path)

    env = os.environ.copy()
    omp_label = "inherited"
    if args.omp_num_threads is not None:
        env["OMP_NUM_THREADS"] = str(args.omp_num_threads)
        omp_label = str(args.omp_num_threads)
    elif "OMP_NUM_THREADS" in env:
        omp_label = env["OMP_NUM_THREADS"]

    if args.corpus is not None:
        corpus_path = Path(args.corpus).resolve()
        if not corpus_path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {corpus_path}")
        corpus_source = f"`{corpus_path}`"
    else:
        corpus_path = work_dir / "smoke_corpus.txt"
        generate_deterministic_corpus(corpus_path, repeats=12)
        corpus_source = "deterministic synthetic smoke corpus"

    bpe_path = work_dir / "bpe.bin"
    tokens_path = work_dir / "data.bin"
    ckpt_dir = work_dir / "ckpts"
    best_ckpt = ckpt_dir / "best.ckpt"

    tokenize_cmd = [
        str(ai_llm),
        "tokenize",
        "--input",
        str(corpus_path),
        "--vocab-size",
        str(args.vocab_size),
        "--out-tokenizer",
        str(bpe_path),
        "--out-tokens",
        str(tokens_path),
    ]
    train_cmd = [
        str(ai_llm),
        "train",
        "--tokens",
        str(tokens_path),
        "--tokenizer",
        str(bpe_path),
        "--layers",
        str(args.layers),
        "--heads",
        str(args.heads),
        "--kv-heads",
        str(args.kv_heads),
        "--d-model",
        str(args.d_model),
        "--seq-len",
        str(args.seq_len),
        "--norm",
        args.norm,
        "--ffn",
        args.ffn,
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
        "--steps",
        str(args.steps),
        "--lr",
        str(args.lr),
        "--warmup-steps",
        str(args.warmup_steps),
        "--clip-norm",
        str(args.clip_norm),
        "--val-split",
        str(args.val_split),
        "--log-every",
        str(args.log_every),
        "--eval-every",
        str(args.eval_every),
        "--save-every",
        str(args.save_every),
        "--save-dir",
        str(ckpt_dir),
        "--seed",
        str(args.seed),
    ]
    if args.d_ff > 0:
        train_cmd.extend(["--d-ff", str(args.d_ff)])

    generate_cmd = [
        str(ai_llm),
        "generate",
        "--checkpoint",
        str(best_ckpt),
        "--tokenizer",
        str(bpe_path),
        "--prompt",
        args.prompt,
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--temperature",
        str(args.temperature),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--rep-penalty",
        str(args.rep_penalty),
        "--seed",
        str(args.seed),
    ]

    tok_proc = run_step(tokenize_cmd, env)
    tok_metrics = parse_tokenize_output(tok_proc.stdout, tokenize_cmd)

    train_proc = run_step(train_cmd, env)
    train_metrics = parse_train_output(train_proc.stdout, train_cmd)

    gen_runs: List[GenerateMetrics] = []
    for _ in range(args.gen_runs):
        gen_proc = run_step(generate_cmd, env)
        gen_runs.append(parse_generate_stats(gen_proc.stderr, generate_cmd))

    train_tps_min = min(train_metrics.tok_per_sec_samples)
    train_tps_max = max(train_metrics.tok_per_sec_samples)
    train_tps_med = statistics.median(train_metrics.tok_per_sec_samples)

    decode_samples = [g.decode_tok_per_sec for g in gen_runs]
    prefill_samples = [g.prefill_tok_per_sec for g in gen_runs]
    decode_med = statistics.median(decode_samples)
    decode_min = min(decode_samples)
    decode_max = max(decode_samples)
    prefill_med = statistics.median(prefill_samples)

    loss_summary = f"`loss`: `{train_metrics.first_loss:.4f} -> {train_metrics.last_loss:.4f}`"
    if train_metrics.first_val_loss is not None and train_metrics.last_val_loss is not None:
        loss_summary += (
            f", `val_loss`: `{train_metrics.first_val_loss:.4f} -> {train_metrics.last_val_loss:.4f}`"
        )
    loss_summary += f", `ppl`: `{train_metrics.first_ppl:.2f} -> {train_metrics.last_ppl:.2f}`"

    eff_tok_per_step = args.batch_size * args.grad_accum * args.seq_len
    mode_tag = "smoke" if args.smoke else "full"
    print(f"### Stage 5 Mini-LLM CPU Benchmark (`ai_llm`, {mode_tag})")
    print()
    print(f"- `ai_llm`: `{ai_llm}`")
    print(f"- `CPU`: `{cpu_label}`")
    print(f"- `compiler`: `{compiler_label}`")
    print(f"- `Eigen`: `{eigen_label}`")
    print(f"- `OMP_NUM_THREADS`: `{omp_label}`")
    print(
        f"- `corpus`: {corpus_source} (`{tok_metrics.input_bytes:,}` bytes -> "
        f"`{tok_metrics.num_tokens:,}` tokens, `vocab_size={tok_metrics.vocab_size}`, "
        f"`{tok_metrics.bytes_per_token:.2f} bytes/token`, "
        f"`{train_metrics.train_tokens:,} / {train_metrics.val_tokens:,}` train/val split)"
    )
    print(
        f"- `model`: `MiniLLM` (`{args.layers}L, H={args.heads}, H_kv={args.kv_heads}, "
        f"d_model={args.d_model}, d_ff={train_metrics.d_ff}, seq_len={args.seq_len}, "
        f"{args.norm} + RoPE + {args.ffn} + weight tying`, **`{train_metrics.params:,}` params**)"
    )
    print()
    print("#### Exact Commands")
    print()
    print(f"- `tokenize`: `{format_cmd(tokenize_cmd)}`")
    print(f"- `train`: `{format_cmd(train_cmd)}`")
    print(f"- `generate` ({args.gen_runs} runs): `{format_cmd(generate_cmd)}`")
    print()
    print("#### Results")
    print()
    print("| Phase | Configuration | Loss / Perplexity | Throughput (CPU) |")
    print("| :--- | :--- | :---: | :---: |")
    print(
        f"| **Train** (`{args.steps}` steps) | "
        f"`batch_size={args.batch_size}, grad_accum={args.grad_accum}` "
        f"(`{eff_tok_per_step:,} tok/step`), `lr={args.lr}`, `warmup={args.warmup_steps}`, "
        f"`clip={args.clip_norm}` | {loss_summary} | "
        f"`{train_tps_min:,.0f}-{train_tps_max:,.0f} tok/s` (median `{train_tps_med:,.0f} tok/s`) |"
    )
    print(
        f"| **Generate** (`KVCache`) | "
        f"`prompt=\"{args.prompt}\"` (`{gen_runs[0].prompt_tokens}` tokens), "
        f"`max_new_tokens={args.max_new_tokens}`, `T={args.temperature}, top_k={args.top_k}, "
        f"top_p={args.top_p}, rep={args.rep_penalty}` ({args.gen_runs} runs) | - | "
        f"Decode: `{decode_med:,.1f} tok/s` median (`{decode_min:,.1f}-{decode_max:,.1f} tok/s`); "
        f"Prefill: `{prefill_med:,.1f} tok/s` median |"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run reproducible Stage 5 (ai_llm) tokenize -> train -> generate CPU benchmarks."
    )
    parser.add_argument(
        "--bin-dir",
        required=True,
        help=(
            "Directory containing Release ai_llm binary (flat dir or CMake build root containing "
            "models/05_mini_llm/ai_llm)."
        ),
    )
    parser.add_argument(
        "--corpus",
        default=None,
        help="Input UTF-8 text corpus path (required unless --smoke is specified).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Generate a deterministic synthetic corpus and use fast smoke defaults for unset flags.",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional working directory for generated tokenizer/tokens/checkpoints (defaults to temp dir).",
    )
    parser.add_argument("--cpu", default=None, help="Optional CPU label override.")
    parser.add_argument("--compiler", default=None, help="Optional compiler label override.")
    parser.add_argument("--eigen-version", default=None, help="Optional Eigen version override.")
    parser.add_argument(
        "--omp-num-threads",
        type=int,
        default=None,
        help="Optional OMP_NUM_THREADS override passed to ai_llm subprocesses (>= 1).",
    )
    parser.add_argument("--vocab-size", type=int, default=None, help="BPE target vocab size.")
    parser.add_argument("--layers", type=int, default=None, help="Decoder layer count.")
    parser.add_argument("--heads", type=int, default=None, help="Query head count.")
    parser.add_argument("--kv-heads", type=int, default=None, help="KV head count.")
    parser.add_argument("--d-model", type=int, default=None, help="Model hidden width.")
    parser.add_argument("--d-ff", type=int, default=0, help="FFN width (0 = model default).")
    parser.add_argument("--seq-len", type=int, default=None, help="Sequence length.")
    parser.add_argument(
        "--norm",
        choices=("rmsnorm", "layernorm"),
        default="rmsnorm",
        help="Pre-Norm type. Default: rmsnorm.",
    )
    parser.add_argument(
        "--ffn",
        choices=("swiglu", "gelu"),
        default="swiglu",
        help="FFN type. Default: swiglu.",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Training micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--steps", type=int, default=None, help="Training steps.")
    parser.add_argument("--lr", default=None, help="Peak AdamW learning rate.")
    parser.add_argument("--warmup-steps", type=int, default=None, help="Warmup steps.")
    parser.add_argument("--clip-norm", default="1.0", help="Global L2 clip norm. Default: 1.0.")
    parser.add_argument("--val-split", default="0.1", help="Contiguous validation split. Default: 0.1.")
    parser.add_argument("--log-every", type=int, default=1, help="Logging interval. Default: 1.")
    parser.add_argument("--eval-every", type=int, default=None, help="Validation eval interval.")
    parser.add_argument("--save-every", type=int, default=None, help="Checkpoint save interval.")
    parser.add_argument("--seed", type=parse_uint32_seed, default=42, help="RNG seed. Default: 42.")
    parser.add_argument("--prompt", default="Once upon", help="Generation prompt.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max tokens to generate.")
    parser.add_argument("--temperature", default="0.8", help="Sampling temperature. Default: 0.8.")
    parser.add_argument("--top-k", type=int, default=40, help="Sampling top-k. Default: 40.")
    parser.add_argument("--top-p", default="0.9", help="Sampling top-p. Default: 0.9.")
    parser.add_argument("--rep-penalty", default="1.1", help="Repetition penalty. Default: 1.1.")
    parser.add_argument("--gen-runs", type=int, default=None, help="Number of generate invocations.")
    return parser


def apply_defaults(args: argparse.Namespace) -> None:
    defaults = (
        {
            "vocab_size": 320,
            "layers": 2,
            "heads": 4,
            "kv_heads": 2,
            "d_model": 32,
            "seq_len": 32,
            "batch_size": 4,
            "grad_accum": 1,
            "steps": 6,
            "lr": "3e-3",
            "warmup_steps": 2,
            "eval_every": 3,
            "save_every": 6,
            "max_new_tokens": 16,
            "gen_runs": 2,
        }
        if args.smoke
        else {
            "vocab_size": 512,
            "layers": 4,
            "heads": 4,
            "kv_heads": 2,
            "d_model": 128,
            "seq_len": 128,
            "batch_size": 8,
            "grad_accum": 2,
            "steps": 40,
            "lr": "1e-3",
            "warmup_steps": 5,
            "eval_every": 10,
            "save_every": 40,
            "max_new_tokens": 100,
            "gen_runs": 3,
        }
    )
    for key, val in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, val)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.corpus is None and not args.smoke:
        parser.error("--corpus is required unless --smoke is set")
    if args.omp_num_threads is not None and args.omp_num_threads < 1:
        parser.error("--omp-num-threads must be >= 1")
    apply_defaults(args)
    if args.steps < 1 or args.gen_runs < 1 or args.max_new_tokens < 1:
        parser.error("--steps, --gen-runs, and --max-new-tokens must be >= 1")
    if args.d_ff < 0 or args.warmup_steps < 0 or args.log_every < 1 or args.eval_every < 1 or args.save_every < 1:
        parser.error("Invalid negative or zero interval/width flag")
    try:
        if args.work_dir is not None:
            work_dir = Path(args.work_dir).resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
            return execute_benchmark(args, work_dir)
        with tempfile.TemporaryDirectory(prefix="ai_llm_bench_") as tmp:
            return execute_benchmark(args, Path(tmp))
    except Exception as exc:  # noqa: BLE001
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
