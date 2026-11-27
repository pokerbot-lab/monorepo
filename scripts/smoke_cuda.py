"""Local end-to-end CUDA + MinIO + Postgres + mTLS smoke test."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
STARTED = re.compile(r"run: (.*?); neural gRPC: (\S+)")
INTERRUPT_AT = "train advantage 2: first optimizer step confirmed by worker"


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=6)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=6)


def check_manifest(path, crash_resume, expected_step):
    s = json.loads(path.read_text())["status"]
    mode = (s["stage"], s["worker_transport"], s["storage"], s["artifact_storage"])
    if mode != ("complete", "mtls", "postgres", "minio") or not s["device"].startswith("cuda"):
        raise RuntimeError(f"unexpected smoke run configuration: {mode}, {s['device']}")
    if len(s["models"]) != 2 or s["inference"]["batches"] <= 0:
        raise RuntimeError("the smoke did not finish both generations with inference")
    for g in s["models"]:
        heads = [g["advantage"], g["policy"]]
        if g["iteration"] == 2:
            heads.append(g["value"]["checkpoint"])
        for h in heads:
            if not math.isfinite(h["loss"]) or not h["model"]["path"].startswith("s3://"):
                raise RuntimeError("expected a finite loss and an S3 checkpoint")
            mem = h["cuda_memory"]
            if not 0 < mem["peak_allocated_bytes"] <= mem["peak_reserved_bytes"]:
                raise RuntimeError("missing or incorrect CUDA peak metrics")
    if list(path.parent.glob("*.pt")) or list(path.parent.glob("*.parquet")):
        raise RuntimeError("MinIO run left model or dataset artifacts in the API directory")
    if crash_resume:
        if s["recovered_generations"] != 1 or s["reused_tasks"] != 25:
            raise RuntimeError("first generation and completed second-generation tasks were not reused")
        if not s["models"][1]["advantage"]["model"]["path"].endswith("advantage-0002-a0002.pt"):
            raise RuntimeError("the interrupted training job was not replaced with a fresh attempt")
        if s["models"][1]["advantage"].get("resumed_from_step", 0) != expected_step:
            raise RuntimeError(f"Advantage did not resume from optimizer step {expected_step}")
    print(f"CUDA, mTLS, and MinIO verified: {path}")


def smoke(binary, crash_resume, optimizer_every):
    with TemporaryDirectory(prefix="pokerlab-cuda-smoke-") as tmp, ExitStack() as stack:
        scratch = Path(tmp)
        pki = scratch / "pki"
        subprocess.run(["bash", str(ROOT / "scripts/worker-pki.sh"), str(pki), "IP:127.0.0.1"], check=True)

        def tls(role):
            return [arg for kind in ("ca", "cert", "key")
                    for arg in (f"--tls-{kind}", str(pki / role / (kind + ".pem")))]

        def start_api(*args):
            api = stack.enter_context(subprocess.Popen([
                binary, "run", "--python", "", "--traverser", "attach", "--http", "",
                "--timeout", "2m", *tls("api"), *args,
            ], cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT))
            stack.callback(stop, api)
            return api

        api = start_api(
            "--iterations", "2", "--continuation", "value", "--value-start-iteration", "2",
            "--value-roots", "32", "--value-validation-roots", "32", "--roots", "16",
            "--strategy-roots", "24", "--steps", "96" if crash_resume else "8", "--eval-seeds", "6",
            "--train-batch", "64", "--workers", "8", "--shard-size", "2", "--traverse-root-workers", "2",
            "--optimizer-checkpoint-every", str(optimizer_every),
        )
        expected_step = min(96, optimizer_every) if crash_resume else 0
        trigger = (f"train advantage-0002: optimizer checkpoint step {expected_step} committed"
                   if expected_step else INTERRUPT_AT)
        logs, workers = {}, {}
        manifest = None
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("POKERLAB_S3_") and k != "POKERLAB_POSTGRES_DSN"}
        env["PYTHONPATH"] = str(ROOT)
        try:
            for line in api.stdout:
                print(line, end="", flush=True)
                if crash_resume and trigger in line:
                    api.kill()
                    break
                match = STARTED.search(line)
                if match is None:
                    continue
                manifest = Path(match[1]) / "manifest.json"
                address = match[2]
                for role, cmd in (
                    ("traverser", [binary, "traverser", "--slots", "8"]),
                    ("neural", [sys.executable, "-m", "neural_agent.worker", "--device", "cuda",
                                "--scratch-dir", str(scratch), "--artifact-cache-mib", "32", "--reconnect"]),
                ):
                    log_path = scratch / f"{role}.log"
                    logs[role] = log_path
                    with log_path.open("w") as log:
                        worker = stack.enter_context(subprocess.Popen(
                            [*cmd, "--address", address, *tls(role)],
                            cwd=scratch, env=env, stdout=log, stderr=subprocess.STDOUT,
                        ))
                    stack.callback(stop, worker)
                    workers[role] = worker
            exit_code = api.wait(timeout=6)
            if manifest is None:
                raise RuntimeError("API did not complete the CUDA smoke run")
            if crash_resume:
                if exit_code != -signal.SIGKILL or any(p.poll() is not None for p in workers.values()):
                    raise RuntimeError("expected only the API to exit after SIGKILL")
                print(f"Restarting API on {address}; keeping GPU worker PID {workers['neural'].pid}", flush=True)
                resumed = start_api("--resume", manifest.parent.name, "--grpc", address)
                for line in resumed.stdout:
                    print(line, end="", flush=True)
                if resumed.wait(timeout=6) or any(p.poll() is not None for p in workers.values()):
                    raise RuntimeError("resume failed or an original worker exited")
                if "discarded training job" not in logs["neural"].read_text():
                    raise RuntimeError("the old training job did not observe stream cancellation")
            elif exit_code:
                raise RuntimeError("API did not complete the CUDA smoke run")
            check_manifest(manifest, crash_resume, expected_step)
        except Exception:
            for path in logs.values():
                print(f"\n{path.name}:\n{path.read_text(errors='replace')}", file=sys.stderr)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="compiled pokerlab CLI")
    parser.add_argument("--crash-resume", action="store_true", help="SIGKILL and resume API without replacing workers")
    parser.add_argument("--optimizer-checkpoint-every", type=int, default=0,
                        help="take optimizer snapshots and cut after the first committed snapshot")
    args = parser.parse_args()
    if not 0 <= args.optimizer_checkpoint_every <= (1 << 30):
        parser.error("invalid optimizer checkpoint interval")
    required = ("POKERLAB_POSTGRES_DSN", "POKERLAB_S3_ENDPOINT",
                "POKERLAB_S3_ACCESS_KEY", "POKERLAB_S3_SECRET_KEY")
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        parser.error("configure local Postgres and MinIO; missing " + ", ".join(missing))
    smoke(str(args.binary.resolve(strict=True)), args.crash_resume, args.optimizer_checkpoint_every)


if __name__ == "__main__":
    main()
