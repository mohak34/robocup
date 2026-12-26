"""Resolve league names to immutable identities without copying checkpoints into the league."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from .policies import BASELINES, Policy


@dataclass(frozen=True)
class Entrant:
    name: str
    digest: str
    path: Path | None = None
    snapshot: int | None = None


def source_digest(*modules: str) -> str:
    digest = hashlib.sha256()
    for module in modules:
        source = Path(__file__).with_name(f"{module}.py").read_bytes()
        digest.update(hashlib.sha256(source).digest())
    return digest.hexdigest()


def _network(path: Path, snapshot: int | None) -> tuple[str, Policy]:
    import torch

    from .train import inference, load_model

    try:
        model = load_model(path, snapshot)
        digest = hashlib.sha256(source_digest("mappo", "entrants", "train").encode())
        digest.update(torch.__version__.encode())
        for key, tensor in sorted(model.actor.state_dict().items()):
            digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
            digest.update(tensor.contiguous().numpy().tobytes())
        return digest.hexdigest(), inference(model)
    except Exception as exc:
        raise ValueError(f"cannot load checkpoint {path}: {exc}") from exc


def identify(spec: str) -> Entrant:
    if spec in BASELINES:
        digest = hashlib.sha256(f"{source_digest('policies')}:{spec}".encode()).hexdigest()
        return Entrant(spec, digest)
    name, sep, source = spec.partition("=")
    if not sep or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}", name) or name in BASELINES:
        raise ValueError(f"expected a baseline or unique label=checkpoint.pt[@iteration]: {spec}")
    path, at, suffix = source.rpartition("@")
    if at and not suffix.isdecimal():
        raise ValueError("snapshot iteration must be a nonnegative integer")
    file = Path(path if at else source).resolve(strict=True)
    snapshot = int(suffix) if at else None
    digest, _ = _network(file, snapshot)
    return Entrant(name, digest, file, snapshot)


def resolve_entrant(player: Entrant) -> Policy:
    if player.path is None:
        return BASELINES[player.name]
    digest, policy = _network(player.path, player.snapshot)
    if digest != player.digest:
        raise ValueError(f"checkpoint changed during league: {player.name}")
    return policy
