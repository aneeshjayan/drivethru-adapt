"""Start the services locally, wait until each is healthy, Ctrl+C stops all.

  python scripts/run_services.py                                  # vLLM in WSL (this GPU) + Parakeet + Kokoro
  python scripts/run_services.py --llm-backend hf                 # transformers generate in-process (slow)
  python scripts/run_services.py --llm none                       # rule extractor only (no LLM)
  python scripts/run_services.py --no-asr --no-tts                # text-only agent (try it with curl)

vLLM is the engine that runs on this Quadro RTX 3000 (compute capability 7.5). SGLang's kernels are built
for 8.0 and newer, so it cannot load a model on this card. vLLM itself is Linux-only, so serve_vllm.sh
runs it inside WSL and the Windows agent calls it at http://127.0.0.1:8010/v1.

Then:  python scripts/live_agent.py --remote http://127.0.0.1:8000     (voice, mic stays open)
Logs: logs/<service>.log. API docs: http://127.0.0.1:<port>/docs
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import httpx

SERVICES = [("tool-server", "dta.services.tool_server:app", 8002),
            ("prompt-server", "dta.services.prompt_server:app", 8001),
            ("rag-server", "dta.services.rag_server:app", 8003),
            ("agent-server", "dta.services.agent_server:app", 8000)]


def _wsl(path: Path) -> str:
    p = path.resolve()
    return f"/mnt/{p.drive[0].lower()}{p.as_posix()[2:]}"


def _hf_home_wsl() -> str:
    home = os.environ.get("HF_HOME", r"D:\huggingface-cache")
    p = Path(home)
    return _wsl(p) if p.drive else home


def start_vllm(args) -> subprocess.Popen:
    script = _wsl(Path(__file__).resolve().parent / "serve_vllm.sh")
    inner = (f"export HF_HOME={shlex.quote(_hf_home_wsl())} "
             f"DTA_LLM={shlex.quote(args.llm)} DTA_VLLM_PORT={args.llm_port} DTA_VLLM_MEM={shlex.quote(args.vllm_mem)}; "
             f"exec bash {shlex.quote(script)}")
    log = open("logs/vllm.log", "w", encoding="utf-8")
    return subprocess.Popen(["wsl.exe", "-e", "bash", "-lc", inner], stdout=log, stderr=subprocess.STDOUT)


def stop_vllm():
    subprocess.run(["wsl.exe", "-e", "bash", "-lc",
                    "if [ -f /tmp/dta-vllm.pid ]; then kill $(cat /tmp/dta-vllm.pid) 2>/dev/null || true; "
                    "rm -f /tmp/dta-vllm.pid; fi"], timeout=20)


def wait_healthy(name: str, url: str, proc: subprocess.Popen):
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"{name} exited; see logs/{name}.log")
        try:
            r = httpx.get(url, timeout=2)
            r.raise_for_status()
            try:
                h = r.json()
            except ValueError:
                h = r.text.strip() or "ok"
            print(f"{name:14s} {url.rsplit('/health', 1)[0]}  ready in {time.time() - t0:.0f}s  {h}", flush=True)
            return
        except httpx.HTTPError:
            time.sleep(1)
        if time.time() - t0 > 600:
            raise SystemExit(f"{name} not healthy after 10 min; see logs/{name}.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="Qwen/Qwen2.5-3B-Instruct-AWQ",
                    help="4-bit 3B fits this 6 GB GPU and phrases the reply; the 1.5B model only picked tools")
    ap.add_argument("--llm-backend", default="vllm", choices=["hf", "vllm"],
                    help="vllm: WSL server on this Turing GPU. hf: in-process transformers generate")
    ap.add_argument("--llm-port", type=int, default=8010)
    ap.add_argument("--vllm-mem", default="0.75", help="fraction of the 6 GB GPU vLLM may reserve")
    ap.add_argument("--llm-device", default="cuda")
    ap.add_argument("--policy", default=None, choices=["rules_first", "llm_first"])
    ap.add_argument("--llm-max-s", default="15", help="LLM generation budget")
    ap.add_argument("--asr-device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--no-asr", action="store_true")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    if args.policy is None:
        args.policy = "llm_first" if args.llm_backend == "vllm" and args.llm.lower() != "none" else "rules_first"
    use_vllm = args.llm_backend == "vllm" and args.llm.lower() != "none"
    Path("logs").mkdir(exist_ok=True)
    env = dict(os.environ, DTA_TOOL_URL=f"http://{args.host}:8002", DTA_PROMPT_URL=f"http://{args.host}:8001",
               DTA_RAG_URL=f"http://{args.host}:8003",
               DTA_LLM=args.llm, DTA_LLM_BACKEND=args.llm_backend,
               DTA_LLM_URL=f"http://{args.host}:{args.llm_port}/v1", DTA_LLM_DEVICE=args.llm_device,
               DTA_LLM_POLICY=args.policy, DTA_LLM_MAX_S=str(args.llm_max_s), DTA_ASR_DEVICE=args.asr_device,
               DTA_LOAD_ASR="0" if args.no_asr else "1", DTA_LOAD_TTS="0" if args.no_tts else "1",
               PYTHONIOENCODING="utf-8")
    if use_vllm:
        env["DTA_TTS_DEVICE"] = "cpu"          # Kokoro on CPU: vLLM keeps the 6 GB GPU
    procs = []
    try:
        if use_vllm:
            procs.append(start_vllm(args))
            wait_healthy("vllm", f"http://{args.host}:{args.llm_port}/health", procs[-1])
        for name, target, port in SERVICES:
            log = open(f"logs/{name}.log", "w", encoding="utf-8")
            procs.append(subprocess.Popen([sys.executable, "-m", "uvicorn", target, "--host", args.host,
                                           "--port", str(port)], env=env, stdout=log, stderr=subprocess.STDOUT))
            wait_healthy(name, f"http://{args.host}:{port}/health", procs[-1])
        print("\nall services up. Ctrl+C to stop.", flush=True)
        while all(p.poll() is None for p in procs):
            time.sleep(1)
        print("a service exited; see logs/", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if use_vllm:
            try:
                stop_vllm()
            except (OSError, subprocess.TimeoutExpired):
                pass
        for p in reversed(procs):
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
