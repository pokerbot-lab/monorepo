from contextlib import contextmanager
import math
import os
from pathlib import Path
import tempfile

import torch

from .artifacts import digest
from .cancellation import ensure_active


@contextmanager
def checkpoint_file(directory, payload, cancel):
    ensure_active(cancel)
    fd, name = tempfile.mkstemp(prefix=".weights-", dir=directory)
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        yield path, digest(path, cancel)
    finally:
        path.unlink(missing_ok=True)


class OptimizerState:
    def __init__(self, plan, device, net, optimizer, rng, retained, seen, three_max=None, batch_size=0,
                 microbatches=1, selection_sha256=""):
        self.plan = plan
        self.device = device
        self.net = net
        self.optimizer = optimizer
        self.rng = rng
        self.observations = (retained, seen)
        self.three_max = three_max
        self.batch_size = batch_size
        self.microbatches = microbatches
        self.selection_sha256 = selection_sha256
        self.runtime = (str(torch.__version__), device.type, torch.get_num_threads())
        if device.type == "cuda":
            self.runtime += torch.cuda.get_device_capability(device)

    def snapshot(self, step, loss_sum):
        data = {
            "schema": "optimizer-v1",
            "plan": self.plan,
            "runtime": self.runtime,
            "observations": self.observations,
            "step": step,
            "loss_sum": loss_sum,
            "weights": self.net.state_dict(),
            "adamw": self.optimizer.state_dict(),
            "python_rng": self.rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        }
        if self.three_max is not None:
            data["three_max_counts"] = (self.three_max.draws.copy(), self.three_max.bonus.copy())
        if self.microbatches > 1 and self.three_max is not None:
            data["sampled_by_format_street"] = self.three_max.sampled_by_format_street.copy()
        if self.selection_sha256:
            data["selection_sha256"] = self.selection_sha256
        return data

    def restore(self, path, step):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("schema") != "optimizer-v1" or data.get("plan") != self.plan or data.get("step") != step:
            raise ValueError("optimizer checkpoint does not match the immutable training plan and step")
        if data.get("runtime") != self.runtime:
            raise ValueError("optimizer checkpoint requires the original PyTorch version, device class and worker thread count")
        if data.get("observations") != self.observations or not math.isfinite(data["loss_sum"]):
            raise ValueError("optimizer checkpoint does not match the rebuilt reservoir or loss history")
        if data.get("selection_sha256", "") != self.selection_sha256:
            raise ValueError("optimizer checkpoint does not match the fit-wide observation order")
        if self.three_max is not None:
            self.three_max.restore(data.get("three_max_counts"), step, self.batch_size, self.microbatches)
        if self.microbatches > 1 and self.three_max is not None:
            counts = data.get("sampled_by_format_street")
            if (not isinstance(counts, list) or len(counts) != 8 or any(n < 0 for n in counts)
                    or sum(counts) != step * self.batch_size * self.microbatches):
                raise ValueError("invalid accumulated replay format counters")
            self.three_max.sampled_by_format_street = counts
        self.net.load_state_dict(data["weights"])
        self.optimizer.load_state_dict(data["adamw"])
        self.rng.setstate(data["python_rng"])
        torch.set_rng_state(data["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(data["cuda_rng"], self.device)
        return data["loss_sum"]
