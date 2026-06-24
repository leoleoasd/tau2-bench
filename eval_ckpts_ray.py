#!/usr/bin/env python
"""
Evaluate one or many model checkpoints on a tau2-bench domain as a Ray job.

Each checkpoint is a Ray task that, on whatever node Ray schedules it (claiming
`--tp` GPUs):

  1. launches a local sglang server for that checkpoint,
  2. waits for it to become healthy,
  3. runs `tau2 run` against it (agent + user on the local server; reward/review
     on Bedrock),
  4. shuts the sglang server down,
  5. copies the results into the output dir and computes pass^k.

Because /data is a shared filesystem, checkpoints and outputs are visible from
every node, so Ray can spread checkpoints across the whole cluster and the driver
collects every result at the end.

RESULT STORAGE (important — a tau2 results file records the model only once, in
`info.agent_info.llm`, never per-simulation):
  - each checkpoint gets its OWN run, served under `--served-model-name <ckpt>` and
    evaluated as `--agent-llm openai/<ckpt>`, so `info.agent_info.llm` identifies it;
  - results land in   <output>/<ckpt_name>/results.json   (full tau2 run dir),
  - and a combined     <output>/summary.json               (pass^k per checkpoint).
Never point two checkpoints at the same output dir / save-to — keep them separate.

Examples
--------
  # explicit list of checkpoints
  python eval_ckpts_ray.py \
      --checkpoints /data/ckpts/step500 /data/ckpts/step1000 \
      --output /data/eval_runs/qwen3.6_retail --domain retail --num-trials 4 --tp 2

  # all checkpoints matching a glob
  python eval_ckpts_ray.py \
      --checkpoint-glob '/data/ckpts/*/hf' \
      --output /data/eval_runs/qwen3.6_retail --domain retail --num-trials 4 --tp 2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import ray
import requests

DEFAULT_REPO = "/data/tau2-bench"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_checkpoint_name(checkpoint: str) -> str:
    """Stable, filesystem-safe name for a checkpoint path.

    Includes the parent dir when the leaf is a generic/numeric name
    (e.g. .../global_step_500/hf -> global_step_500_hf).
    """
    p = Path(checkpoint.rstrip("/"))
    name = p.name
    generic = {"hf", "huggingface", "actor", "model", "ckpt", "checkpoint", "policy"}
    if name.lower() in generic or name.isdigit():
        name = f"{p.parent.name}_{name}"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "ckpt"


def find_free_port(low: int = 21000, high: int = 45000) -> int:
    """Pick a free port in a bounded low range.

    sglang derives internal ports (gRPC, nccl, ...) by offsetting --port, so an
    OS-assigned high ephemeral port can overflow past 65535. Stay well below it.
    """
    import random

    for _ in range(200):
        port = random.randint(low, high)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("could not find a free port")


def aws_env() -> dict:
    """Pass through AWS / region env so the Bedrock judge works on any node."""
    env = {k: v for k, v in os.environ.items() if k.startswith("AWS_")}
    env.setdefault("AWS_REGION", os.environ.get("AWS_REGION", "us-east-1"))
    env.setdefault("AWS_DEFAULT_REGION", env["AWS_REGION"])
    return env


def wait_until_healthy(port: int, proc: subprocess.Popen, timeout: float, tag: str) -> None:
    """Poll /health until ready; fail fast if the server process dies."""
    deadline = time.time() + timeout
    url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"[{tag}] sglang exited early with code {proc.returncode}")
        try:
            if requests.get(url, timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(5)
    raise TimeoutError(f"[{tag}] sglang not healthy after {timeout:.0f}s")


def stop_server(proc: subprocess.Popen, tag: str) -> None:
    if proc.poll() is not None:
        return
    print(f"[{tag}] stopping sglang (pid {proc.pid})...", flush=True)
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=30)


# --------------------------------------------------------------------------- #
# per-checkpoint Ray task
# --------------------------------------------------------------------------- #
def _evaluate_checkpoint(checkpoint: str, cfg: dict) -> dict:
    """Launch sglang for `checkpoint`, run tau2, tear down, return a summary dict.

    Runs inside a Ray task that has claimed `cfg['tp']` GPUs; Ray has already set
    CUDA_VISIBLE_DEVICES, which the sglang subprocess (and its TP workers) inherit.
    """
    name = make_checkpoint_name(checkpoint)
    repo = Path(cfg["repo"])
    venv_py = repo / ".venv" / "bin" / "python"
    python = str(venv_py) if venv_py.exists() else sys.executable
    port = find_free_port()
    run_name = f"{name}_{cfg['domain']}_{cfg['stamp']}"
    tag = name

    # tau2 reads domain data from, and writes simulations under, TAU2_DATA_DIR.
    data_dir = Path(os.environ.get("TAU2_DATA_DIR", repo / "data"))
    results_dir = data_dir / "simulations" / run_name

    base_env = {**os.environ, **aws_env(), "TAU2_DATA_DIR": str(data_dir)}

    server = None
    try:
        # 1. launch inference server -------------------------------------------
        gpu_ids = ray.get_gpu_ids()
        engine = cfg.get("engine", "sglang")
        print(f"[{tag}] launching {engine} on port {port}, GPUs {gpu_ids} "
              f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})", flush=True)
        server_env = dict(base_env)
        if engine == "vllm":
            # vLLM JIT-compiles the Qwen3.5 GDN (linear-attention) kernel at
            # startup, which needs `ninja` + a matching CUDA `nvcc` on PATH and
            # CUDA_HOME set; otherwise engine init fails.
            vllm_bin = cfg["vllm_bin"]
            extra_path = f"{os.path.dirname(vllm_bin)}:{cfg['cuda_home']}/bin"
            server_env["PATH"] = extra_path + ":" + server_env.get("PATH", "")
            server_env["CUDA_HOME"] = cfg["cuda_home"]
            server_cmd = [
                vllm_bin, "serve", checkpoint,
                "--served-model-name", name,
                "--tensor-parallel-size", str(cfg["tp"]),
                "--host", "127.0.0.1", "--port", str(port),
                "--reasoning-parser", cfg["reasoning_parser"],
                "--enable-auto-tool-choice",
                "--tool-call-parser", cfg["tool_call_parser"],
                "--language-model-only",
                "--trust-remote-code",
                "--distributed-executor-backend", "mp",
                # Hybrid (Mamba/GDN linear-attention) models allocate one Mamba
                # cache block per concurrent sequence; the default max_num_seqs
                # (1024) can exceed the blocks that fit at high tp, breaking
                # CUDA-graph capture. We only run ~max_concurrency sequences.
                "--max-num-seqs", str(cfg["vllm_max_num_seqs"]),
                "--gpu-memory-utilization", str(cfg["gpu_mem_util"]),
            ]
        else:
            server_cmd = [
                python, "-m", "sglang.launch_server",
                "--model-path", checkpoint,
                "--served-model-name", name,
                "--tp", str(cfg["tp"]),
                "--host", "127.0.0.1", "--port", str(port),
                "--tool-call-parser", cfg["tool_call_parser"],
                "--reasoning-parser", cfg["reasoning_parser"],
                "--trust-remote-code",
                "--log-level", "warning",
            ]
        server = subprocess.Popen(server_cmd, env=server_env, cwd=str(repo))
        wait_until_healthy(port, server, cfg["startup_timeout"], tag)
        print(f"[{tag}] {engine} healthy on :{port}", flush=True)

        # 2. run tau2 -----------------------------------------------------------
        endpoint = json.dumps({
            "api_base": f"http://127.0.0.1:{port}/v1",
            "api_key": "dummy",
            "temperature": cfg["temperature"],
            # Cap per-turn generation so a degenerate checkpoint can't run away
            # to the context limit (thinking models can emit huge reasoning).
            "max_tokens": cfg["max_tokens"],
        })
        # Agent = the checkpoint under test (local sglang). User simulator = a
        # FIXED reference model (Bedrock) so the user side is consistent across
        # checkpoints and doesn't break when a checkpoint is degenerate.
        user_args = json.dumps({"temperature": cfg["temperature"]})
        tau2_cmd = [
            python, "-m", "tau2.cli", "run",
            "--domain", cfg["domain"],
            "--num-trials", str(cfg["num_trials"]),
            "--max-concurrency", str(cfg["max_concurrency"]),
            "--agent-llm", f"openai/{name}", "--agent-llm-args", endpoint,
            "--user-llm", cfg["user_model"], "--user-llm-args", user_args,
            "--save-to", run_name,
            "--auto-resume",
        ]
        if cfg["max_steps"]:
            tau2_cmd += ["--max-steps", str(cfg["max_steps"])]
        if cfg["sim_timeout"]:
            # Per-sim wallclock cap: kills a hung/runaway simulation so one bad
            # sim can't block its checkpoint (and its GPU slot) indefinitely.
            tau2_cmd += ["--timeout", str(cfg["sim_timeout"])]
        if cfg["num_tasks"]:
            tau2_cmd += ["--num-tasks", str(cfg["num_tasks"])]
        if cfg["auto_review"]:
            tau2_cmd += ["--auto-review", "--review-model", cfg["review_model"]]

        # Route every openai-provider call (agent + user = openai/<ckpt>) to THIS
        # checkpoint's local server, so any tau2 path that doesn't forward the
        # llm-args api_base still hits the local server instead of api.openai.com.
        base_url = f"http://127.0.0.1:{port}/v1"
        run_env = {
            **base_env,
            # Provider creds for the user-sim / judge models (e.g. Azure gpt-5.2),
            # passed from the driver since remote Ray workers don't inherit them.
            **cfg.get("provider_env", {}),
            "OPENAI_API_KEY": "dummy",
            "OPENAI_API_BASE": base_url,
            "OPENAI_BASE_URL": base_url,
            # The internal reward judges (NL-assertion grading, env interface)
            # default to gpt-4.1; without OpenAI access point them at Bedrock so
            # they don't (a) auth-fail on the dummy key or (b) get redirected to
            # the local thinking model and return unparseable JSON.
            "TAU2_LLM_NL_ASSERTIONS": cfg.get("nl_assertion_model") or cfg["review_model"],
            "TAU2_LLM_ENV_INTERFACE": cfg["review_model"],
        }
        print(f"[{tag}] running tau2: {' '.join(tau2_cmd)}", flush=True)
        rc = subprocess.run(tau2_cmd, env=run_env, cwd=str(repo)).returncode
        if rc != 0:
            raise RuntimeError(f"[{tag}] tau2 run exited with code {rc}")

    finally:
        if server is not None:
            stop_server(server, tag)

    # 3. collect results + metrics ---------------------------------------------
    results_json = results_dir / "results.json"
    if not results_json.exists():
        raise FileNotFoundError(f"[{tag}] expected results at {results_json}")

    out_ckpt_dir = Path(cfg["output"]) / name
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    # copy the full run dir (results.json + any per-sim files) into the output
    for item in results_dir.iterdir():
        dst = out_ckpt_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    metrics = _compute_metrics(out_ckpt_dir / "results.json")
    summary = {
        "checkpoint": checkpoint,
        "checkpoint_name": name,
        "run_name": run_name,
        "results_path": str(out_ckpt_dir / "results.json"),
        **metrics,
    }
    print(f"[{tag}] done: avg_reward={metrics.get('avg_reward'):.4f} "
          f"pass^k={metrics.get('pass_hat_ks')}", flush=True)
    return summary


def _compute_metrics(results_json: Path) -> dict:
    """Use tau2's own metrics (avg reward + pass^k) on a saved results file."""
    from tau2.data_model.simulation import Results
    from tau2.metrics.agent_metrics import compute_metrics

    results = Results.load(results_json)
    m = compute_metrics(results)
    return {
        "avg_reward": float(m.avg_reward),
        "pass_hat_ks": {int(k): float(v) for k, v in m.pass_hat_ks.items()},
        "total_simulations": getattr(m, "total_simulations", None),
        "total_tasks": getattr(m, "total_tasks", None),
        "avg_agent_cost": float(getattr(m, "avg_agent_cost", 0.0) or 0.0),
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def resolve_checkpoints(args) -> list[str]:
    ckpts: list[str] = list(args.checkpoints or [])
    if args.checkpoint_glob:
        ckpts += sorted(glob.glob(args.checkpoint_glob))
    # de-dup, keep order
    seen, out = set(), []
    for c in ckpts:
        c = c.rstrip("/")
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    if not out:
        raise SystemExit("No checkpoints given. Use --checkpoints or --checkpoint-glob.")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="+", help="One or more checkpoint dirs (HF format).")
    p.add_argument("--checkpoint-glob", help="Glob expanded to checkpoint dirs, e.g. '/data/ckpts/*/hf'.")
    p.add_argument("--output", required=True, help="Output dir (shared FS). Per-ckpt subdirs + summary.json.")
    p.add_argument("--domain", default="retail", help="tau2 domain (default: retail).")
    p.add_argument("--num-trials", type=int, default=4, help="Trials per task → pass^1..N (default: 4).")
    p.add_argument("--num-tasks", type=int, default=None, help="Limit tasks (default: all).")
    p.add_argument("--max-steps", type=int, default=None, help="Max agent steps per sim (default: tau2 default).")
    p.add_argument("--sim-timeout", type=int, default=900, help="Per-sim wallclock cap in seconds; kills runaway sims (default: 900). 0 disables.")
    p.add_argument("--max-tokens", type=int, default=16384, help="Max tokens per generation, caps runaway thinking (default: 16384).")
    p.add_argument("--tp", type=int, default=2, help="GPUs per checkpoint server / tensor-parallel size (default: 2).")
    p.add_argument("--max-concurrency", type=int, default=16, help="Concurrent sims per checkpoint (default: 16).")
    p.add_argument("--engine", choices=["sglang", "vllm"], default="sglang", help="Inference server engine (default: sglang).")
    p.add_argument("--vllm-bin", default="/data/.local/share/uv/tools/vllm/bin/vllm", help="Path to the vllm executable (for --engine vllm).")
    p.add_argument("--cuda-home", default="/usr/local/cuda-12.9", help="CUDA toolkit dir for vLLM GDN-kernel JIT (nvcc); put on PATH + CUDA_HOME.")
    p.add_argument("--vllm-max-num-seqs", type=int, default=256, help="vLLM max_num_seqs (cap for hybrid Mamba-cache models; >= max-concurrency).")
    p.add_argument("--gpu-mem-util", type=float, default=0.92, help="vLLM --gpu-memory-utilization.")
    p.add_argument("--tool-call-parser", default="qwen3_coder", help="tool-call parser (default: qwen3_coder).")
    p.add_argument("--reasoning-parser", default="qwen3", help="reasoning parser (default: qwen3).")
    p.add_argument("--review-model", default="bedrock/us.anthropic.claude-sonnet-4-6",
                   help="Reward/LLM-judge model (litellm string). Default: Bedrock Sonnet 4.6.")
    p.add_argument("--user-model", default="bedrock/us.anthropic.claude-sonnet-4-6",
                   help="Fixed user-simulator model (litellm string). Default: Bedrock Sonnet 4.6.")
    p.add_argument("--nl-assertion-model", default=None,
                   help="Model for NL-assertion reward grading (litellm string). Default: same as --review-model.")
    p.add_argument("--no-review", action="store_true", help="Disable --auto-review (skip the Bedrock judge).")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--startup-timeout", type=float, default=2400, help="Seconds to wait for sglang health (default: 2400).")
    p.add_argument("--repo", default=DEFAULT_REPO, help=f"tau2-bench repo root (default: {DEFAULT_REPO}).")
    p.add_argument("--ray-address", default="auto", help="Ray address (default: auto).")
    args = p.parse_args()

    checkpoints = resolve_checkpoints(args)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    cfg = {
        "repo": args.repo,
        "output": args.output,
        "domain": args.domain,
        "num_trials": args.num_trials,
        "num_tasks": args.num_tasks,
        "max_steps": args.max_steps,
        "sim_timeout": args.sim_timeout,
        "max_tokens": args.max_tokens,
        "tp": args.tp,
        "max_concurrency": args.max_concurrency,
        "engine": args.engine,
        "vllm_bin": args.vllm_bin,
        "cuda_home": args.cuda_home,
        "vllm_max_num_seqs": args.vllm_max_num_seqs,
        "gpu_mem_util": args.gpu_mem_util,
        "tool_call_parser": args.tool_call_parser,
        "reasoning_parser": args.reasoning_parser,
        "review_model": args.review_model,
        "user_model": args.user_model,
        "nl_assertion_model": args.nl_assertion_model,
        "auto_review": not args.no_review,
        "temperature": args.temperature,
        "startup_timeout": args.startup_timeout,
        "stamp": stamp,
        # Forward provider creds (Azure / extra) to remote workers via cfg.
        "provider_env": {k: v for k, v in os.environ.items()
                         if k.startswith(("AZURE_", "OPENROUTER_", "GEMINI_", "VERTEX"))},
    }

    # Resume: a checkpoint's results are only copied to <output>/<name>/ once it
    # fully completes, so an existing results.json means it's done — skip it.
    summaries, failures = [], {}
    to_run = []
    for c in checkpoints:
        done_path = Path(args.output) / make_checkpoint_name(c) / "results.json"
        if done_path.exists():
            try:
                m = _compute_metrics(done_path)
                summaries.append({"checkpoint": c, "checkpoint_name": make_checkpoint_name(c),
                                  "run_name": None, "results_path": str(done_path), **m})
                print(f"[{make_checkpoint_name(c)}] already done, skipping (avg_reward={m['avg_reward']:.4f})")
                continue
            except Exception:
                pass  # unreadable -> re-run
        to_run.append(c)

    ray.init(address=args.ray_address, ignore_reinit_error=True)
    print(f"Evaluating {len(to_run)} checkpoint(s) ({len(checkpoints) - len(to_run)} already done) "
          f"on domain '{args.domain}', {args.tp} GPU(s) each, {args.num_trials} trial(s):")
    for c in to_run:
        print(f"  - {c}  ->  {make_checkpoint_name(c)}")

    remote = ray.remote(num_gpus=args.tp, num_cpus=2)(_evaluate_checkpoint)
    refs = {c: remote.remote(c, cfg) for c in to_run}

    for c, ref in refs.items():
        try:
            summaries.append(ray.get(ref))
        except Exception as e:  # one bad checkpoint shouldn't sink the rest
            failures[make_checkpoint_name(c)] = repr(e)
            print(f"[{make_checkpoint_name(c)}] FAILED: {e}", flush=True)

    summary_path = Path(args.output) / "summary.json"
    summary_path.write_text(json.dumps(
        {"stamp": stamp, "domain": args.domain, "num_trials": args.num_trials,
         "results": summaries, "failures": failures}, indent=2, default=str))

    print("\n==================== SUMMARY ====================")
    print(f"{'checkpoint':<32} {'avg_reward':>10}  pass^k")
    for s in sorted(summaries, key=lambda x: x["checkpoint_name"]):
        pk = ", ".join(f"{k}:{v:.3f}" for k, v in sorted(s["pass_hat_ks"].items()))
        print(f"{s['checkpoint_name']:<32} {s['avg_reward']:>10.4f}  {pk}")
    for name, err in failures.items():
        print(f"{name:<32} {'FAILED':>10}  {err}")
    print(f"\nWritten: {summary_path}")


if __name__ == "__main__":
    main()
