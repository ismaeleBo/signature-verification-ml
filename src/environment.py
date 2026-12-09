"""Su che cosa ha girato un esperimento: macchina, versioni, commit e impronta degli ingressi."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch


def fingerprint(path: Path) -> str:
    """Primi 16 caratteri dello SHA-256 del file: bastano a dire se due file sono uguali."""
    if not Path(path).exists():
        return "assente"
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
    """Righe `voce, valore` per <prefisso>ambiente.csv; `inputs` mappa un nome a un file di ingresso."""
    import sklearn
    # conta solo il codice: un documento non committato non cambia i numeri
    modified = bool(_git("status", "--porcelain", "--untracked-files=no", "--", "src"))
    gpu = (torch.cuda.get_device_name(0) if device.type == "cuda"
           else "GPU Apple (MPS)" if device.type == "mps" else "nessuna")
    entries = {"piattaforma": device.type, "gpu": gpu, "sistema": platform.platform(),
               "architettura": platform.machine(), "python": platform.python_version(),
               "torch": torch.__version__, "cuda": torch.version.cuda or "",
               "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else "",
               "numpy": np.__version__, "scikit_learn": sklearn.__version__,
               "batch_valutazione": eval_batch,
               "commit": _git("rev-parse", "--short", "HEAD") + ("+modifiche" if modified else "")}
    for name, path in inputs.items():
        entries[f"sha256_{name}"] = fingerprint(path)
    return [{"voce": k, "valore": v} for k, v in entries.items()]
