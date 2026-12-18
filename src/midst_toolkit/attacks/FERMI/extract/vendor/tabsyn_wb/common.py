"""Portable paths, provenance, atomic completion records and fixed protocol."""
import hashlib
import json
import os
import platform
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor"))


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def protocol(data, work, cfg):
    """Fail rather than silently reuse a workspace with different data/config/code."""
    manifest = load(Path(data) / "manifest.json")
    code = {str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob("*.py"))
            if "__pycache__" not in p.parts and ".venv" not in p.parts}
    obj = {"config": cfg, "manifest_sha256": sha(Path(data) / "manifest.json"),
           "code_sha256": code}
    obj["run_id"] = digest(obj)
    path = Path(work) / "protocol.json"
    if path.exists() and load(path)["run_id"] != obj["run_id"]:
        raise RuntimeError("Data/config/code changed: use a NEW work directory; do not overwrite prior measurements")
    if not path.exists():
        save(path, obj)
    return manifest, obj["run_id"]


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environment():
    import joblib
    import pandas
    import scipy
    import sklearn
    import torch
    return {"python": sys.version, "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pandas.__version__, "scipy": scipy.__version__,
            "joblib": joblib.__version__, "sklearn": sklearn.__version__,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def split(cfg):
    p = np.random.default_rng(cfg["split_seed"]).permutation(cfg["n_folders"]) + 1
    targets = sorted(map(int, p[:cfg["n_targets"]]))
    shadows = sorted(map(int, p[cfg["n_targets"]:]))
    return shadows, targets


def folder(data, dataset, k):
    return Path(data) / dataset / f"folder_{k:02d}"


def modeldir(work, dataset, stream, k):
    return Path(work) / "models" / dataset / stream / f"folder_{k:02d}"


def featdir(work, dataset, k):
    return Path(work) / "features" / dataset / f"folder_{k:02d}"


def require_audit(data, work):
    p = Path(work) / "audit.json"
    if not p.exists() or not load(p).get("passed"):
        raise RuntimeError("Run audit successfully before training/extraction")
    if load(p)["manifest_sha256"] != sha(Path(data) / "manifest.json"):
        raise RuntimeError("Data manifest differs from the audited one")
