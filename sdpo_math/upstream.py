"""Reject an accidentally imported, unrelated, or unpatched verl checkout."""

import hashlib
import importlib.util
from pathlib import Path
import subprocess

from . import UPSTREAM_COMMIT


def require_upstream():
    spec = importlib.util.find_spec("verl")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the pinned SDPO fork using scripts/install_upstream.sh")
    root = Path(spec.origin).resolve().parent.parent
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if result.returncode or result.stdout.strip() != UPSTREAM_COMMIT:
        raise RuntimeError(f"Expected editable lasgroup/SDPO commit {UPSTREAM_COMMIT}")
    from inspect import signature
    from verl.trainer.ppo.core_algos import compute_self_distillation_loss

    if "return_token_details" not in signature(compute_self_distillation_loss).parameters:
        raise RuntimeError("Apply upstream/token-details.patch using scripts/install_upstream.sh")
    for name, expected in PINNED_HASHES.items():
        if expected != hashlib.sha256((root / name).read_bytes()).hexdigest():
            raise RuntimeError(f"Native implementation has changed: {name}")
    return root


PINNED_HASHES = {
    "verl/trainer/ppo/core_algos.py": "2357afc34fc288819ac58df37f1a0d679392a373b234a1c3c176b3522a4d334c",
    "verl/workers/actor/dp_actor.py": "cfb30b67b30f61e63966e84a3bdcc894937e5d9eba0bcc42e6210030c03e7fbd",
    "verl/trainer/ppo/ray_trainer.py": "bb7312f2c503e62e219b4d7efc7fde196872eea7f34445430850a1436608a388",
    "verl/workers/fsdp_workers.py": "cbb13e80f4df109a6bb5b1771551bf7965b75a2935d5f619d54b871f83c2be80",
}
