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
    def __init__(self, device, limit=16, max_batch=0):
        self.device = device
        self.max_batch = max_batch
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
        return self.predict(model, x).tolist()

    def predict(self, model, x):
        # Frozen archive opponents keep their original action space. The first
        # six slots and 32 globals are identical; history includes exact raises.
        legacy = x[-1].size(1) == 10 and not getattr(model, "grid10", False)
        if legacy:
            x = x[0], x[1][:, :32].contiguous(), x[2], x[3], x[4][:, :6].contiguous()
        with INFER_LOCK, torch.inference_mode():
            n = x[-1].size(0)
            if self.max_batch and n > self.max_batch:
                rows = torch.cat([model(*(t[i:i+self.max_batch] for t in x)).float().cpu()
                                  for i in range(0, n, self.max_batch)])
            else:
                rows = model(*x).float().cpu()
            if rows.shape != x[-1].shape:
                raise ValueError("policy output does not match action grid")
            if legacy:
                rows = torch.nn.functional.pad(rows, (0, 4))
        return rows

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


def packed_inputs(reader, job, device):
    """Accept only the fixed obs-v2 ABI. Copy the entire batch to CUDA once."""
    n, t, a = job["n"], job["t"], job["a"]
    if sys.byteorder != "little" or not (1 <= n <= 512 and 0 <= t <= 512 and a in (6, 10)):
        raise ValueError("invalid packed observation dimensions")
    size = n*(7*8 + t*6*8 + (26+a)*4 + t + a)
    if job["bytes"] != size:
        raise ValueError("packed input length mismatch")
    buf = bytearray(size)
    if reader.readinto(buf) != size:
        raise EOFError("short packed input")
    raw = torch.frombuffer(buf, dtype=torch.uint8).to(device)
    cards, events, g, padding, legal = raw.split([n*56, n*t*48, n*(26+a)*4, n*t, n*a])
    return (cards.view(torch.int64).view(n, 7), g.view(torch.float32).view(n, 26+a),
            events.view(torch.int64).view(n, t, 6), padding.view(torch.bool).view(n, t),
            legal.view(torch.bool).view(n, a))


def serve(conn):
    reader = conn.makefile("rb")
    for line in reader:
        if not line.strip():
            continue
        closing = False
        job, payload = {}, b""
        try:
            job = json.loads(line)
            if job["cmd"] == "infer_packed":
                x = packed_inputs(reader, job, POOL.device)
                rows = POOL.predict(POOL.get(job["model"]), x)
                payload = rows.numpy().tobytes()
                body = {"bytes": len(payload)}
                del x, rows
            else:
                body = handle(job)
        except Exception as exc:  # keep the daemon alive on a bad job
            traceback.print_exc()
            if not isinstance(job, dict):
                job = {}
            closing = job.get("cmd") == "infer_packed"
            body = {"error": f"{type(exc).__name__}: {exc}"}
        closing = bool(body.pop("closing", False))
        out = {"id": job.get("id")} if isinstance(job, dict) else {"id": None}
        out.update(body)
        conn.sendall((json.dumps(out, separators=(",", ":")) + "\n").encode() + payload)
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
    device = configure_device(a.device, 2)
    if device.type == "cuda" and "HAWK_CUDA_FRACTION" in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ["HAWK_CUDA_FRACTION"]), device.index)
    POOL = Pool(device, a.models, int(os.environ.get("HAWK_MAX_BATCH", "0")))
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
