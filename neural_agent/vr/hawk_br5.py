"""Prepare BR5 on CPU and run it after a shortened Main4 assessment."""
import base64
import json
from pathlib import Path
import subprocess
import sys

from .hawk_v28 import publish, train
from .hawk_v29 import RULES, checksum, compare


def prepare(w):
    import torch
    from .hawk_grid10 import widen
    from .observations import collate

    torch.set_num_threads(2)
    torch.manual_seed(292000)
    old = torch.jit.load(str(w.parent/"generation-3/BR2-grid10.pt"), map_location="cpu").eval()
    model = torch.jit.script(widen(old))
    probes = []
    for path in sorted((w/"round-3/rows").glob("decisions-*.jsonl")):
        with path.open() as f:
            probes.extend(base64.b64decode(json.loads(next(f))["obs"]) for _ in range(32))
    error = 0.
    with torch.no_grad():
        for i in range(0, len(probes), 128):
            args = collate(probes[i:i+128], torch.device("cpu"))
            a, b = old(*args), model(*args)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
            error = max(error, (a-b).abs().max().item())
    if not probes:
        raise ValueError("missing probes")
    dest = w/"br-5/initial.pt"
    dest.parent.mkdir()
    with dest.open("xb") as f:
        torch.jit.save(model, f)
    dest.chmod(0o400)
    checksum(dest)
    counts = [sum(p.numel() for p in m.parameters()) for m in (old, model)]
    report = dict(parameters=counts, probes=len(probes), max_error=error, ffn=800)
    print(report)
    (dest.parent/"migration.json").write_text(json.dumps(report))


def scores(w):
    d = w/"assessment"
    result = {}
    for f in sorted(d.glob("student-*.json")):
        key = f.stem.removeprefix("student-")
        try:
            rows = [json.loads(p.read_text()) for p in (d/f"parent-{key}.json", f)]
        except json.JSONDecodeError:
            continue  # interrupted write at cutoff
        for row, source in zip(rows, (w.parent/"generation-3/Main3.pt", w/"round-3/train/model.pt")):
            if row["rules_id"] != RULES or row["players"][0]["path"] != str(source):
                raise ValueError(key)
        result[key] = compare(*rows)
    if "Main3-three" not in result:
        raise ValueError("missing Main4 comparison")
    return result


def run(w):
    report = dict(promote=True, decision="manual_early_acceptance",
                  full_gate_completed=False, arenas=scores(w))
    with (w/"assessment/gate.json").open("x") as f:
        json.dump(report, f, indent=2)
    publish(w/"round-3/train/model.pt", w/"Main4.pt")
    train(w, "BR2", response=True, grid10=True, br4=True, resume=True, wide_br5=True)


def resume(w, final_round=False):
    out = w/"br-5"
    rows = out/("round-3/rows" if final_round else "round-1/rows")
    if not (out/"wta.json").is_file() or not rows.is_dir():
        raise ValueError("missing BR5 checkpoint")
    train(w, "BR2", response=True, grid10=True, br4=True, resume=True,
          wide_br5=True, restart_br5=True, final_round=final_round)


if __name__ == "__main__":
    w = Path(sys.argv[2]).resolve()
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"],
                   cwd=w.parent/"generation-3", check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", w/"inputs.sha256",
                    w/"packed.sha256", w/"round-3/candidate.sha256"], check=True)
    if sys.argv[1] == "finish":
        resume(w, final_round=True)
    else:
        {"prepare": prepare, "run": run, "resume": resume}[sys.argv[1]](w)
