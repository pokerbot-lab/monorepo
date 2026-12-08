"""A digest-pinned executable model; no imported Python model class for inference."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
from zipfile import ZipFile, is_zipfile

import torch

from .artifacts import digest
from .cancellation import ensure_active


BUNDLE = "pokerlab-torchscript-v1"
LEGACY = "poker-transformer-v1"
MANIFEST = "pokerlab.json"
INPUTS = ["cards:i64[B,7]", "globals:f32[B,32]", "events:i64[B,H,6]", "padding:bool[B,H]", "legal:bool[B,6]"]
OUTPUT = "regrets:f32[B,6]"


def read_manifest(path):
    if not is_zipfile(path):
        return None
    with ZipFile(path) as archive:
        entries = [item for item in archive.infolist() if item.filename.endswith("/extra/" + MANIFEST)]
        if not entries:
            return None
        if len(entries) != 1 or entries[0].file_size > 64 * 1024:
            raise ValueError("invalid portable model manifest")
        manifest = json.loads(archive.read(entries[0]))
    if manifest.get("bundle") != BUNDLE or manifest.get("inputs") != INPUTS or manifest.get("output") != OUTPUT:
        raise ValueError("unsupported portable model contract")
    return manifest


def load_graph(path, device):
    # Do not call .eval() after loading: the stable Advantage archive
    # deliberately saves the Transformer encoder on its unfused path.
    return torch.jit.load(str(path), map_location=device)


def bundle_weights(graph):
    # ScriptModule serializes some non-persistent buffers from the eager module.
    return {name: value for name, value in graph.state_dict().items()
            if name not in {"groups", "chip_fields", "clock_ratios"}}


def regret_matching(pred, legal):
    pos = pred.clamp_min(0) * legal
    mass = pos.sum(1, keepdim=True)
    safe = torch.where(mass > 0, mass, torch.ones_like(mass))
    return torch.where(mass > 0, pos/safe, legal / legal.sum(1, keepdim=True))


def parity(expected, actual, legal):
    values = (expected-actual).abs()[legal]
    decisions = (regret_matching(expected, legal)-regret_matching(actual, legal)).abs()
    return float(values.max()), float(decisions.max())


def export_graph(path, net, metadata, examples):
    net.eval()
    if metadata.get("stable_advantage_inference"):
        net.use_training_encoder_path()
    manifest = {**metadata, "bundle": BUNDLE, "inputs": INPUTS, "output": OUTPUT, "torch": str(torch.__version__)}
    graph = torch.jit.script(net)
    with path.open("wb") as stream:
        torch.jit.save(graph, stream, _extra_files={MANIFEST: json.dumps(manifest, sort_keys=True)})
        stream.flush()
        os.fsync(stream.fileno())
    # Verify the reloaded archive, not the pre-export in-memory object.
    device = next(net.parameters()).device
    restored = load_graph(path, device)
    with torch.inference_mode():
        for x in examples:
            raw, decisions = parity(net(*x), restored(*x), x[-1])
            if not (raw <= 2e-5 and decisions <= 2e-3):
                raise ValueError(f"portable graph changed legal output: {raw=:.4g}, {decisions=:.4g}")


@contextmanager
def model_bundle_file(directory, net, metadata, examples, cancel):
    ensure_active(cancel)
    fd, name = tempfile.mkstemp(prefix=".model-bundle-", dir=directory)
    os.close(fd)
    path = Path(name)
    try:
        export_graph(path, net, metadata, examples)
        yield path, digest(path, cancel)
    finally:
        path.unlink(missing_ok=True)
