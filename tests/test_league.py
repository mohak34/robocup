import json
from pathlib import Path

import pytest

from robocup import league
from robocup.env import MatchConfig
from robocup.league import run_league
from robocup.replay import encode_replay, load_replay

PLAYERS = ["shape", "chase", "idle"]
CONFIG = MatchConfig(steps=5, scenario="breakaway")


def artifacts(root: Path) -> dict[Path, bytes]:
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*.json")}


def test_role_swaps_and_parallel_resume_are_byte_identical(tmp_path: Path) -> None:
    serial, resumed, parallel = (tmp_path / name for name in ("one", "resume", "two"))
    expected = run_league(serial, PLAYERS, CONFIG, [7, 8])
    assert expected["completed"] == expected["scheduled"] == 12
    partial = run_league(resumed, PLAYERS, CONFIG, [8, 7], limit=5)
    assert partial["completed"] == 5 and not (resumed / "report.json").exists()
    saved = {p: p.stat().st_ino for p in (resumed / "games").iterdir()}
    assert run_league(resumed, PLAYERS[::-1], CONFIG, [7, 8], workers=2) == expected
    assert all(p.stat().st_ino == inode for p, inode in saved.items())
    assert run_league(parallel, PLAYERS, CONFIG, [7, 8], workers=2) == expected
    assert artifacts(serial) == artifacts(resumed) == artifacts(parallel)
    for seed in (7, 8):
        forward, info = load_replay(serial / f"games/{seed}.shape.chase.json")
        reverse, swapped = load_replay(serial / f"games/{seed}.chase.shape.json")
        assert forward[0] == reverse[0]
        assert info["teams"] == ["shape", "chase"]
        assert swapped["teams"] == ["chase", "shape"]
        assert info["seed"] == swapped["seed"] == seed


def test_damage_wrong_fixture_and_manifest_mismatch(tmp_path: Path) -> None:
    def run(repair: bool = False) -> dict[str, object]:
        return run_league(tmp_path, PLAYERS[:2], CONFIG, [8], repair=repair)

    before = run()
    a, b = sorted((tmp_path / "games").glob("*.json"))
    intact = a.read_bytes()
    damaged = json.loads(intact)
    damaged["metadata"]["metrics"][0]["kick"] += 1
    a.write_text(json.dumps(damaged))
    with pytest.raises(ValueError, match="checksum"):
        run()
    assert not (tmp_path / "report.json").exists()
    a.write_bytes(intact)
    frames, metadata = load_replay(a)
    metrics = metadata["metrics"]
    assert isinstance(metrics, list)
    metrics[0]["win"] = 1 - metrics[0]["win"]
    a.write_bytes(encode_replay(frames, metadata, checksum=True))
    with pytest.raises(ValueError, match="metrics disagree"):
        run()
    a.write_bytes(b.read_bytes())
    with pytest.raises(ValueError, match="fixture identity"):
        run()
    assert run(repair=True) == before
    assert a.read_bytes() == intact
    with pytest.raises(ValueError, match="manifest mismatch"):
        run_league(tmp_path, PLAYERS[:2], MatchConfig(steps=6), [8], repair=True)
    assert run() == before
    a.rename(tmp_path / "backup")
    a.mkdir()
    with pytest.raises(OSError, match="regular replay"):
        run(repair=True)
    assert not (tmp_path / "report.json").exists()


def test_failed_commit_leaves_only_completed_games(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replace = Path.replace

    def interrupt(self: Path, target: Path) -> Path:
        if target.name == "7.shape.chase.json":
            raise OSError("simulated failed replace")
        return replace(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(ValueError, match="7.shape.chase.json.*failed replace"):
            run_league(tmp_path, PLAYERS[:2], CONFIG, [7])
    assert len(list((tmp_path / "games").iterdir())) == 1
    assert not (tmp_path / "report.json").exists()
    assert run_league(tmp_path, PLAYERS[:2], CONFIG, [7])["completed"] == 2


def test_invalid_schedule_and_exclusive_writer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct"):
        run_league(tmp_path, PLAYERS, CONFIG, [1, 1])
    with pytest.raises(ValueError, match="uniquely"):
        run_league(tmp_path, ["idle", "idle"], CONFIG, [0])
    with pytest.raises(ValueError, match="workers"):
        run_league(tmp_path, PLAYERS, CONFIG, [0], workers=0)
    with league._exclusive(tmp_path), pytest.raises(ValueError, match="coordinator"):
        run_league(tmp_path, PLAYERS, CONFIG, [0])


def test_network_identity_and_frozen_selector(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from robocup.train import Config, Trainer

    checkpoint, copy = tmp_path / "player.pt", tmp_path / "copy.pt"
    Trainer(Config(hidden=8)).save(checkpoint)
    copy.write_bytes(checkpoint.read_bytes())
    out = tmp_path / "league"
    with pytest.raises(ValueError, match="duplicate policy content"):
        run_league(out, [f"first={checkpoint}", f"alias={copy}@0"], CONFIG, [3])
    with pytest.raises(ValueError, match="snapshot"):
        run_league(out, [f"net={copy}@9", "shape"], CONFIG, [3])
    rng = torch.get_rng_state()
    first = run_league(out, [f"net={checkpoint}@0", "shape"], CONFIG, [3])
    assert first == run_league(out, [f"net={copy}", "shape"], CONFIG, [3])
    parallel = tmp_path / "parallel"
    assert first == run_league(parallel, [f"net={copy}", "shape"], CONFIG, [3], workers=2)
    assert artifacts(out) == artifacts(parallel)
    assert torch.equal(torch.get_rng_state(), rng)
    Trainer(Config(hidden=8, seed=43)).save(copy)
    with pytest.raises(ValueError, match="manifest mismatch"):
        run_league(out, [f"net={copy}", "shape"], CONFIG, [3])
    data = torch.load(copy, map_location="cpu", weights_only=True)
    data["config"]["hidden"] = 9
    torch.save(data, copy)
    with pytest.raises(ValueError, match="width disagrees"):
        run_league(out, [f"net={copy}", "shape"], CONFIG, [3])
    copy.write_bytes(b"invalid checkpoint")
    with pytest.raises(ValueError, match="cannot load checkpoint"):
        run_league(out, [f"net={copy}", "shape"], CONFIG, [3])
