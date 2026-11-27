"""Launch the five-line Chip-EV experiment after durable preflight and a GPU lease."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile

from .fixed_cohort_compare import binary_sha256
from .fixed_cohort_finalize import describe_history
from .full_cfr import commit_json, demand, read_json, wait_for_pilot


def verify_preflight(path, binary):
    smoke = read_json(path / "receipt.json")
    plan = read_json(path / "plan.json")
    m = read_json(path / smoke["run"] / "manifest.json")
    rows = smoke["records"]
    demand(Path(plan["command"][0]).resolve() == binary and m["status"]["stage"] == "complete"
           and m["options"]["hand_chip_regret"] and m["options"]["population_replay"] == 2
           and m["options"]["expire_regret_payloads"] and len(rows) == 15,
           "missing successful five-line preflight with this binary")
    demand(sum(row["advantage_resumed_from_step"] >= 16 for row in rows) == 1
           and all(row["hand_chip_regret"]["aborted_roots"] == 0 for row in rows)
           and all(row["replay_iterations"] == [2, 3] for row in rows if row["iteration"] == 3),
           "preflight did not recover the interrupted fit or retire the oldest replay")
    return smoke["run"]


def command_for(binary, directory, reference):
    cmd = [str(binary), *reference[1:]]
    changes = {"--out": directory, "--http": "127.0.0.1:8807", "--workers": 16, "--shard-size": 128,
               "--traverse-root-workers": 4, "--traverse-rollout-workers": 0, "--population-replay": 2}
    for flag, val in changes.items():
        demand(cmd.count(flag) == 1, f"expected one {flag} in the frozen rollout reference")
        cmd[cmd.index(flag) + 1] = str(val)
    cmd.extend(["--hand-chip-regret", "--stable-advantage-inference"])
    return cmd


def ensure_gpu_budget(directory):
    demand(shutil.disk_usage(directory).free >= 12 << 30, "less than 12 GiB local free disk")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=process_name",
                                    "--format=csv,noheader"], text=True, timeout=5)
    demand(not any("python" in line.lower() or "pokerlab" in line.lower() for line in apps.splitlines()),
           "CUDA worker still owns the GPU; not starting a competing run")
    memory = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free",
                                      "--format=csv,noheader,nounits"], text=True, timeout=5)
    demand(int(memory.strip()) >= 3500, "less than 3500 MiB free on the GPU")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 8807))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--preflight", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True, help="rollout launcher directory for matched settings")
    p.add_argument("--after-pid", type=int, default=0)
    p.add_argument("--after-marker", default="")
    p.add_argument("--out", type=Path, default=Path("runs"))
    a = p.parse_args()
    demand(bool(a.after_pid) == bool(a.after_marker), "supply both dependency PID and its command marker")
    demand(os.environ.get("PYTORCH_ALLOC_CONF") == "per_process_memory_fraction:0.25",
           "require the CUDA allocator cap used by the rollout reference")
    binary, reference = a.binary.resolve(), a.reference.resolve()
    smoke_run = verify_preflight(a.preflight.resolve(), binary)
    control = read_json(reference / "plan.json")
    control_manifest, = reference.glob("run-*/manifest.json")
    demand(read_json(control_manifest)["status"]["stage"] == "complete", "rollout reference is not complete")
    directory = Path(tempfile.mkdtemp(prefix="fixed-five-hand-chip-cuda.", dir=a.out)).resolve()
    command = command_for(binary, directory, control["command"])
    worker_paths = ["neural_agent/worker.py", "neural_agent/network.py", "neural_agent/proto/lab_pb2.py"]
    plan = {"protocol": "fixed-five-hand-chip-cuda-v1", "command": command, "binary_sha256": binary_sha256(binary),
            "preflight": smoke_run, "preflight_receipt_sha256": binary_sha256(a.preflight / "receipt.json"),
            "worker_sources": {path: binary_sha256(Path(path)) for path in worker_paths},
            "rollout_reference": str(control_manifest), "policy_every_iteration": True,
            "policy_milestones": [2, 4, 8], "no_selection": True,
            "dependency": {"pid": a.after_pid, "marker": a.after_marker}}
    commit_json(directory / "plan.json", plan)
    print(directory, flush=True)
    wait_for_pilot(a.after_pid, a.after_marker, timeout_seconds=12 * 60 * 60)
    demand(binary_sha256(binary) == plan["binary_sha256"]
           and all(binary_sha256(Path(path)) == sha for path, sha in plan["worker_sources"].items()),
           "binary or worker changed after preflight; refusing to start")
    ensure_gpu_budget(directory)
    with (directory / "cuda-preflight.log").open("x") as log:
        subprocess.run([".venv-cuda/bin/python", "-m", "unittest",
                        "neural_agent.test_worker.TestWorker.test_stable_advantage_inference_matches_fit_and_preserves_legacy"],
                       stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    ensure_gpu_budget(directory)
    with (directory / "training.log").open("x", buffering=1) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as child:
            commit_json(directory / "launch.json", {"pid": child.pid, "at": datetime.now(timezone.utc).isoformat()})
            for line in child.stdout:
                log.write(line)
                if "Postgres ledger: " in line or "worker: cuda" in line or "fixed cohort " in line:
                    print(line.strip(), flush=True)
            status = child.wait()
    commit_json(directory / "training-exit.json", {"exit_code": status, "at": datetime.now(timezone.utc).isoformat()})
    demand(status == 0, f"training exited with code {status}")
    manifest, = directory.glob("run-*/manifest.json")
    m = read_json(manifest)
    lines, milestones = describe_history(m)
    demand(m["options"]["hand_chip_regret"] and m["options"]["population_replay"] == 2
           and m["options"]["stable_advantage_inference"]
           and not (manifest.parent / "selected-policy.json").exists(), "unexpected final recipe or publication")
    commit_json(directory / "training-summary.json", {"run": manifest.parent.name, "milestones": milestones, "lines": lines})


if __name__ == "__main__":
    main()
