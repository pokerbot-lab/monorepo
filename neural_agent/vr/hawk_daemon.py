"""One long-lived Python process that serves many Hawk models and runs fits.

The collector, the arena and the trainers all talk to this daemon over a Unix
socket with newline-delimited JSON. A single process means one torch runtime
and one CUDA context instead of one per model: eight policy servers cost about
700 MB RSS each, the pool costs about 700 MB in total plus 14 MB per model.

Commands
    {"id":1,"cmd":"infer","model":"/path/model.pt","observations":["<b64>"]}
    {"id":2,"cmd":"load","model":"/path/model.pt"}
    {"id":3,"cmd":"train","args":["/rows","/model.pt","/out",...]}
    {"id":4,"cmd":"critic","args":[...]}
    {"id":5,"cmd":"ping"}
"""
import argparse
import base64
import json
import os
import socket
import sys
import threading
import traceback
from collections import OrderedDict
from pathlib import Path

import torch

from .fit import configure_device
from .observations import collate

INFER_LOCK = threading.Lock()


class Pool:
    def __init__(self, device, limit=16):
        self.device = device
        self.limit = max(1, limit)
        self.models = OrderedDict()
        self.lock = threading.Lock()

    def get(self, path):
        with self.lock:
            item = self.models.get(path)
            try:
                stamp = os.path.getmtime(path)
            except OSError:
                stamp = 0.0
            if item is not None and item[1] >= stamp:
                self.models.move_to_end(path)
                return item[0]
            if item is not None:
                print(f"pool: reload {path}", file=sys.stderr, flush=True)
                self.models.pop(path, None)
            model = torch.jit.load(path, map_location=self.device).eval()
            self.models[path] = (model, stamp)
            while len(self.models) > self.limit:
                old, _ = self.models.popitem(last=False)
                print(f"pool: evict {old}", file=sys.stderr, flush=True)
            print(f"pool: load {path}", file=sys.stderr, flush=True)
            return model

    def infer(self, path, observations):
        model = self.get(path)
        x = collate(observations, self.device)
        with INFER_LOCK, torch.inference_mode():
            rows = model(*x).float().cpu()
        return rows.tolist()

    def stats(self):
        with self.lock:
            return {"models": list(self.models), "device": str(self.device), "limit": self.limit}


POOL = None


def run_train(module_name, args, extra_env=None):
    module = __import__(module_name, fromlist=["main"])
    # Training and inference never overlap in the loop, so the resident pool is
    # evicted first: five reference models plus a microbatch of activations do
    # not fit next to a full model pool on an 8 GB card.
    with POOL.lock:
        if POOL.models:
            print(f"pool: evict {len(POOL.models)} models for training", file=sys.stderr, flush=True)
            POOL.models.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    saved = {}
    for key, value in (extra_env or {}).items():
        saved[key] = os.environ.get(key)
        os.environ[key] = value
    os.environ["HAWK_POOL_INSIDE"] = "1"
    try:
        module.main(args)
        return {"ok": True}
    except SystemExit as exc:
        return {"ok": exc.code in (None, 0), "exit": exc.code}
    finally:
        os.environ.pop("HAWK_POOL_INSIDE", None)
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def handle(job):
    cmd = job.get("cmd")
    if cmd == "ping":
        return {"stats": POOL.stats()}
    if cmd == "infer":
        obs = [base64.b64decode(x, validate=True) for x in job["observations"]]
        return {"rows": POOL.infer(job["model"], obs)}
    if cmd == "load":
        POOL.get(job["model"])
        return {"ok": True}
    if cmd == "unload":
        with POOL.lock:
            POOL.models.pop(job["model"], None)
        return {"ok": True}
    if cmd == "train":
        return run_train("neural_agent.vr.hawk_v2_train", job["args"], job.get("env"))
    if cmd == "v25":
        return run_train("neural_agent.vr.hawk_v25", job["args"])
    if cmd == "imitate":
        return run_train("neural_agent.vr.hawk_imitate", job["args"])
    if cmd == "critic":
        return run_train("neural_agent.vr.hawk_critic_train", job["args"], job.get("env"))
    if cmd == "exit":
        return {"ok": True, "closing": True}
    raise ValueError(f"unknown command {cmd!r}")


def serve(conn):
    reader = conn.makefile("rb")
    for line in reader:
        if not line.strip():
            continue
        closing = False
        try:
            job = json.loads(line)
            body = handle(job)
        except Exception as exc:  # keep the daemon alive on a bad job
            traceback.print_exc()
            job = job if isinstance(locals().get("job"), dict) else {}
            body = {"error": f"{type(exc).__name__}: {exc}"}
        closing = bool(body.pop("closing", False))
        out = {"id": job.get("id")} if isinstance(job, dict) else {"id": None}
        out.update(body)
        conn.sendall((json.dumps(out, separators=(",", ":")) + "\n").encode())
        if closing:
            break
    conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True, help="Unix socket path to listen on")
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", type=int, default=16, help="resident model limit")
    a = p.parse_args()
    global POOL
    POOL = Pool(configure_device(a.device, 2), a.models)
    path = Path(a.socket)
    if path.exists():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(16)
    print(f"hawk-daemon listening on {path} device={a.device}", file=sys.stderr, flush=True)
    try:
        while True:
            conn, _ = server.accept()
            threading.Thread(target=serve, args=(conn,), daemon=True).start()
    finally:
        server.close()
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
