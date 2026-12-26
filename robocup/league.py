"""A single coordinator commits complete games. Workers never write to the run directory."""

import hashlib
import json
import multiprocessing
import os
import platform
import stat
from collections.abc import Generator, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .entrants import Entrant, identify, resolve_entrant, source_digest
from .env import Match, MatchConfig, possession
from .evaluation import record_match
from .replay import encode_replay, load_replay
from .standings import GameResult, standings

MAX_WORKERS = 4


@dataclass(frozen=True)
class Fixture:
    home: Entrant
    away: Entrant
    seed: int
    config: MatchConfig
    league_id: str

    @property
    def path(self) -> str:
        return f"games/{self.seed}.{self.home.name}.{self.away.name}.json"

    def metadata(self) -> dict[str, object]:
        return {
            "league": self.league_id,
            "seed": self.seed,
            "teams": [self.home.name, self.away.name],
            "policies": [self.home.digest, self.away.digest],
            "config": asdict(self.config),
        }


def _json(data: object) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _commit(path: Path, data: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False, prefix=".pending-") as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            pending.replace(path)
            _sync_directory(path.parent)
        finally:
            pending.unlink(missing_ok=True)


@contextmanager
def _exclusive(out: Path) -> Generator[None, None, None]:
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another coordinator owns {out}") from exc
        yield
    finally:
        os.close(fd)


def _prepare(out: Path, manifest: bytes) -> None:
    path = out / "manifest.json"
    if path.exists():
        if path.read_bytes() != manifest:
            raise ValueError("manifest mismatch: restore original inputs or choose another --out")
    elif any(not item.name.startswith(".pending-") for item in out.iterdir()):
        raise ValueError("refusing nonempty league directory without a manifest")
    else:
        _commit(path, manifest)
    games = out / "games"
    if games.is_symlink():
        raise ValueError("games must be a local directory")
    games.mkdir(exist_ok=True)
    _sync_directory(out)


# Each spawned worker checks the network it actually loaded, then reuses that frozen copy.
_policy = lru_cache(maxsize=8)(resolve_entrant)


def _play(fixture: Fixture) -> tuple[GameResult, bytes]:
    game = Match(fixture.config, fixture.seed)
    frames = record_match(game, _policy(fixture.home), _policy(fixture.away))
    metrics = game.metrics(0), game.metrics(1)
    result = GameResult(fixture.home.name, fixture.away.name, fixture.seed, metrics)
    return result, encode_replay(frames, {**fixture.metadata(), "metrics": metrics}, checksum=True)


def _read(path: Path, fixture: Fixture) -> GameResult:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise OSError(f"expected regular replay file: {path}")
    frames, metadata = load_replay(path, require_checksum=True)
    metrics = metadata.pop("metrics", None)
    if metadata != fixture.metadata():
        raise ValueError("wrong fixture identity")
    if (
        len(frames) != fixture.config.steps + 1
        or frames[0].step
        or frames[-1].step != fixture.config.steps
    ):
        raise ValueError("incomplete trajectory")
    audit = Match(fixture.config, fixture.seed)
    first = frames[0]
    if (
        first.pos != audit.world.pos.tolist()
        or first.ball != audit.world.ball.tolist()
        or first.score != [0, 0]
        or first.events
        or first.owner != possession(audit.world)
    ):
        raise ValueError("wrong initial world")
    previous_x = first.ball[0]
    for frame in frames[1:]:
        audit.tick = frame.step
        audit.account(frame.events, frame.owner, frame.ball[0] - previous_x)
        if audit.score != frame.score:
            raise ValueError(f"inconsistent score at tick {frame.step}")
        # Goals cut to a fresh kickoff at the origin.
        previous_x = 0.0 if any(e.kind == "goal" for e in frame.events) else frame.ball[0]
    expected = audit.metrics(0), audit.metrics(1)
    if _json(metrics) != _json(expected):
        raise ValueError("metrics disagree with trajectory")
    return GameResult(fixture.home.name, fixture.away.name, fixture.seed, expected)


def _init_worker(has_network: bool) -> None:
    if has_network:
        import torch

        torch.set_num_threads(1)


def _run(out: Path, jobs: list[Fixture], workers: int) -> Iterator[GameResult]:
    active: Fixture | None = None
    has_network = any(f.home.path or f.away.path for f in jobs)
    threads = None
    try:
        if workers == 1:
            if has_network:
                import torch

                threads = torch.get_num_threads()
                torch.set_num_threads(1)
            for active in jobs:
                result, payload = _play(active)
                _commit(out / active.path, payload)
                yield result
            return
        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(has_network,),
        ) as pool:
            queue = iter(jobs)
            pending = {}
            while True:
                while len(pending) < workers and (job := next(queue, None)) is not None:
                    pending[pool.submit(_play, job)] = job
                if not pending:
                    break
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    active = pending.pop(future)
                    result, payload = future.result()
                    _commit(out / active.path, payload)
                    yield result
    except Exception as exc:
        where = active.path if active else "worker startup"
        raise ValueError(f"league failed at {where}: {exc}; rerun to resume") from exc
    finally:
        _policy.cache_clear()
        if threads is not None:
            import torch

            torch.set_num_threads(threads)


def run_league(
    out: Path,
    policies: Sequence[str],
    config: MatchConfig,
    seeds: Sequence[int],
    *,
    workers: int = 1,
    limit: int | None = None,
    repair: bool = False,
) -> dict[str, object]:
    """Validate completed games on every run. Only fully paired schedules get a report."""
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be positive")
    if (
        not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("expected distinct nonnegative seeds")
    roster = sorted(map(identify, policies), key=lambda p: p.name)
    if len(roster) < 2 or len({p.name.casefold() for p in roster}) != len(roster):
        raise ValueError("need at least two uniquely named policies")
    if len({p.digest for p in roster}) != len(roster):
        raise ValueError("duplicate policy content")
    manifest = {
        "version": 1,
        "config": asdict(config),
        "seeds": sorted(seeds),
        "policies": {p.name: p.digest for p in roster},
        "engine": source_digest("types", "physics", "env", "evaluation"),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    contents = _json(manifest)
    league_id = hashlib.sha256(contents).hexdigest()
    schedule = [
        Fixture(home, away, seed, config, league_id)
        for seed in sorted(seeds)
        for home, away in permutations(roster, 2)
    ]
    with _exclusive(out):
        report_path = out / "report.json"
        _prepare(out, contents)
        rows, todo = [], []
        try:
            for fixture in schedule:
                path = out / fixture.path
                try:
                    rows.append(_read(path, fixture))
                    continue
                except FileNotFoundError:
                    pass
                except (ValueError, OverflowError, RecursionError) as exc:
                    if not repair:
                        raise ValueError(f"invalid {path}: {exc}; use --repair to replay") from exc
                todo.append(fixture)
        except (ValueError, OSError):
            report_path.unlink(missing_ok=True)
            _sync_directory(out)
            raise
        if todo:
            report_path.unlink(missing_ok=True)
            _sync_directory(out)
            rows.extend(_run(out, todo[:limit], workers))
        progress: dict[str, object] = {
            "league": league_id,
            "completed": len(rows),
            "scheduled": len(schedule),
        }
        if len(rows) < len(schedule):
            return progress
        report = {
            **progress,
            "games": [f.path for f in schedule],
            "standings": standings(rows),
        }
        _commit(report_path, _json(report))
        return report
