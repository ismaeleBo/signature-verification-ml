"""Where an experiment ran: machine, versions, commit and input fingerprints."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch


def fingerprint(path: Path) -> str:
    """First 16 hex digits of the file's SHA-256: enough to tell whether two files are equal."""
    if not Path(path).exists():
        return "missing"
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def environment_rows(device: torch.device, eval_batch: int, inputs: dict[str, Path]) -> list[dict]:
    """`key, value` rows for <prefix>environment.csv; `inputs` maps a name to an input file."""
    import sklearn
    # only code counts: an uncommitted document does not change the numbers
    modified = bool(_git("status", "--porcelain", "--untracked-files=no", "--", "src"))
    gpu = (torch.cuda.get_device_name(0) if device.type == "cuda"
           else "Apple GPU (MPS)" if device.type == "mps" else "none")
    entries = {"platform": device.type, "gpu": gpu, "system": platform.platform(),
               "architecture": platform.machine(), "python": platform.python_version(),
               "torch": torch.__version__, "cuda": torch.version.cuda or "",
               "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else "",
               "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32 if device.type == "cuda" else "",
               "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else "",
               "numpy": np.__version__, "scikit_learn": sklearn.__version__,
               "eval_batch": eval_batch,
               "commit": _git("rev-parse", "--short", "HEAD") + ("+modified" if modified else "")}
    for name, path in inputs.items():
        entries[f"sha256_{name}"] = fingerprint(path)
    return [{"key": k, "value": v} for k, v in entries.items()]
