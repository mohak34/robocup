import json
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from robocup.replay import Frame, load_replay, save_replay, write_svg
from robocup.types import Event


def frame(step: int) -> Frame:
    pos = [[[x, y] for y in (-2.0, 0.0, 2.0)] for x in (-2.5, 2.5)]
    return Frame(step, pos, [0.0, 0.0], [0, 0], [], None)


def test_recording_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "match.json"
    frames = [frame(0), replace(frame(3), events=[Event("pass_attempt", 0, 1, 2)], owner=(0, 1))]
    metadata: dict[str, object] = {"seed": 13, "teams": ["left", "right"]}
    save_replay(path, frames, metadata)
    assert load_replay(path) == (frames, metadata)
    data = json.loads(path.read_text())
    data["version"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="version"):
        load_replay(path)


def test_reject_invalid_recording(tmp_path: Path) -> None:
    path = tmp_path / "match.json"
    save_replay(path, [frame(0)], {})
    data = json.loads(path.read_text())
    data["frames"][0]["pos"][0].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="teams"):
        load_replay(path)
    with pytest.raises(ValueError, match="increasing"):
        write_svg(tmp_path / "match.svg", [frame(1), frame(1)])


def test_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "snapshot.svg"
    snapshot = replace(frame(625), owner=(1, 2), events=[Event("touch", 1, 2)])
    write_svg(path, [snapshot])
    svg = ET.parse(path)
    assert svg.find(".//{*}animate") is None
    assert svg.find(".//{*}animateTransform") is None
    labels = {el.text for el in svg.findall(".//{*}text")}
    assert {"A0", "A1", "A2", "B0", "B1", "B2", "01:02", "Ball: B2", "Touch: B2"} <= labels
    assert svg.find(".//*[@id='ball']") is not None


def test_animation_timing_and_goal_reset(tmp_path: Path) -> None:
    path = tmp_path / "match.svg"
    kick = replace(frame(8), ball=[4.0, 0.0], events=[Event("kick", 0, 1)])
    shot = replace(frame(10), ball=[5.5, 0.0])
    goal = replace(frame(11), score=[1, 0], events=[Event("goal", 0)])
    write_svg(path, [kick, shot, goal])
    svg = ET.parse(path)
    labels = {el.text for el in svg.findall(".//{*}text")}
    assert {"Kick: A1", "Goal: A", "00:00", "00:01", "0 : 0", "1 : 0"} <= labels
    motion = svg.find(".//*[@id='ball']/{*}animateTransform")
    assert motion is not None
    assert motion.attrib["repeatCount"] == "indefinite"
    assert motion.attrib["dur"] == "0.4s"
    assert motion.attrib["keyTimes"] == "0;0.5;0.75;0.75;1"
    assert motion.attrib["values"] == "320,0;440,0;440,0;0,0;0,0"
    trail = svg.find(".//{*}polyline/{*}animate")
    assert trail is not None
    assert set(trail.attrib["values"].split(";")[-1].split()) == {"0,0"}

    on_line = replace(goal, ball=[6.0, 0.0])
    reset = replace(frame(12), score=[1, 0])
    write_svg(path, [shot, on_line, reset])
    motion = ET.parse(path).find(".//*[@id='ball']/{*}animateTransform")
    assert motion is not None
    assert motion.attrib["values"] == "440,0;480,0;480,0;0,0;0,0"
