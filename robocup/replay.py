"""Portable match recordings and standalone SVG plots. No simulator needed for playback."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement

from .types import BALL_R, DT, GOAL, HALF_X, HALF_Y, ROBOT_R, Event, N

VERSION = 1
TEAMS = ("A", "B")
COLORS = ("#65daff", "#ff9277")
SCALE = 80
X, Y = int(HALF_X * SCALE), int(HALF_Y * SCALE)


@dataclass
class Frame:
    step: int
    pos: list[list[list[float]]]
    ball: list[float]
    score: list[int]
    events: list[Event]
    owner: tuple[int, int] | None


def _validate(frames: list[Frame]) -> None:
    if not frames:
        raise ValueError("Replay needs at least one frame")
    previous = -1
    for f in frames:
        if type(f.step) is not int or f.step <= previous:
            raise ValueError("Replay steps must be nonnegative and strictly increasing")
        previous = f.step
        if len(f.pos) != 2 or any(len(team) != N for team in f.pos):
            raise ValueError(f"Expected two teams of {N} players")
        for point in [f.ball, *f.pos[0], *f.pos[1]]:
            if len(point) != 2 or not all(math.isfinite(v) for v in point):
                raise ValueError("Expected finite xy coordinates")
        if len(f.score) != 2 or any(type(s) is not int or s < 0 for s in f.score):
            raise ValueError("Invalid score")
        if f.owner is not None:
            team, player = f.owner
            if (
                type(team) is not int
                or type(player) is not int
                or team not in range(2)
                or player not in range(N)
            ):
                raise ValueError("Invalid owner")
        for e in f.events:
            if (
                not isinstance(e.kind, str)
                or any(type(v) is not int for v in (e.team, e.player, e.target))
                or e.team not in range(2)
                or e.player not in range(-1, N)
                or e.target not in range(-1, N)
            ):
                raise ValueError("Invalid replay event")


def encode_replay(
    frames: list[Frame], metadata: dict[str, object], *, checksum: bool = False
) -> bytes:
    _validate(frames)
    data: dict[str, object] = {
        "version": VERSION,
        "metadata": metadata,
        # Positions and scores were copied at capture time. Encoding only reads them.
        "frames": [
            {
                "step": f.step,
                "pos": f.pos,
                "ball": f.ball,
                "score": f.score,
                "events": [vars(e) for e in f.events],
                "owner": f.owner,
            }
            for f in frames
        ],
    }
    if checksum:
        data["sha256"] = _digest(data)
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def _digest(data: dict[str, object]) -> str:
    canonical = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def save_replay(path: Path, frames: list[Frame], metadata: dict[str, object]) -> None:
    path.write_bytes(encode_replay(frames, metadata))


def load_replay(
    path: Path, *, require_checksum: bool = False
) -> tuple[list[Frame], dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != VERSION
    ):
        raise ValueError("Unsupported replay version")
    if require_checksum or "sha256" in data:
        expected = data.pop("sha256", None)
        if expected != _digest(data):
            raise ValueError("Replay checksum mismatch")
    frames = []
    try:
        if not isinstance(data["metadata"], dict) or not isinstance(data["frames"], list):
            raise TypeError("Invalid replay data")
        for row in data["frames"]:
            row["events"] = [Event(**e) for e in row["events"]]
            if row["owner"] is not None:
                row["owner"] = tuple(row["owner"])
            frames.append(Frame(**row))
        _validate(frames)
    except (TypeError, KeyError) as exc:
        raise ValueError("Invalid replay frame") from exc
    return frames, data["metadata"]


def _point(xy: list[float]) -> str:
    return f"{round(xy[0] * SCALE)},{round(-xy[1] * SCALE)}"


def _annotations(frames: list[Frame]) -> list[str]:
    priority = {"goal": 5, "interception": 4, "pass_complete": 3, "pass_attempt": 2, "kick": 1}
    labels = []
    message, until = "", -1
    for f in frames:
        if f.step >= until:
            message = ""
        e = max(f.events, key=lambda event: priority.get(event.kind, 0), default=None)
        if e and (e.kind != "touch" or not message):
            until = f.step + round(1.2 / DT)
            actor = TEAMS[e.team] + (str(e.player) if e.player >= 0 else "")
            target = f" to {TEAMS[e.team]}{e.target}" if e.target >= 0 else ""
            kind = e.kind.replace("_", " ").capitalize()
            message = f"{kind}: {actor}{target}"
        labels.append(message)
    return labels


def _pitch(svg: Element) -> Element:
    pitch = SubElement(svg, "g", transform=f"translate({X + 40} {Y + 80})")
    lines = SubElement(pitch, "g", fill="none", stroke="#b3dbcf", **{"stroke-width": "2"})
    SubElement(
        lines, "rect", x=str(-X), y=str(-Y), width=str(2 * X), height=str(2 * Y), fill="#174b42"
    )
    SubElement(lines, "path", d=f"M0 {-Y}V{Y}")
    SubElement(lines, "circle", r=str(SCALE))
    for sign in (-1, 1):
        SubElement(
            lines,
            "path",
            d=f"M{sign * X} {-GOAL * SCALE}h{sign * 25}v{2 * GOAL * SCALE}h{-sign * 25}",
        )
    return pitch


def write_svg(path: Path, frames: list[Frame]) -> None:
    """Loop interpolated poses at simulation speed, or draw one stationary snapshot."""
    _validate(frames)
    width, height = 2 * X + 80, 2 * Y + 160
    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox=f"0 0 {width} {height}",
        fill="#ffffff",
        **{"font-family": "sans-serif", "font-size": "25"},
    )
    SubElement(svg, "title").text = "Robot football: Team A attacks right, Team B attacks left"
    SubElement(svg, "rect", width="100%", height="100%", fill="#10222b")
    pitch = _pitch(svg)
    ticks = frames[-1].step - frames[0].step + 1
    timing = {"dur": f"{ticks * DT:g}s", "repeatCount": "indefinite"}
    times = [f"{(f.step - frames[0].step) / ticks:.9g}" for f in frames]

    def labels(x: int, y: int, texts: list[str], anchor: str = "start") -> None:
        # Encode changes only. Each distinct label has one text node, even for repeated touches.
        group = SubElement(svg, "g", transform=f"translate({x} {y})", **{"text-anchor": anchor})
        changes: dict[str, list[int]] = {}
        last = ""
        for i, text in enumerate(texts):
            if text != last:
                if last:
                    changes[last].append(i)
                if text:
                    changes.setdefault(text, []).append(i)
                last = text
        for text, indices in changes.items():
            initial = indices[0] == 0
            if not initial:
                indices.insert(0, 0)
            states = [
                "visible" if initial == (i % 2 == 0) else "hidden" for i in range(len(indices))
            ]
            node = SubElement(group, "text", visibility=states[0])
            node.text = text
            if len(indices) > 1:
                SubElement(
                    node,
                    "animate",
                    timing,
                    attributeName="visibility",
                    calcMode="discrete",
                    values=";".join(states),
                    keyTimes=";".join(times[i] for i in indices),
                )

    for team, x in enumerate((40, 245)):
        SubElement(svg, "text", x=str(x), y="49", fill=COLORS[team]).text = f"Team {TEAMS[team]}"
    labels(185, 49, [f"{f.score[0]} : {f.score[1]}" for f in frames], "middle")
    seconds = [int(round(f.step * DT, 6)) for f in frames]
    labels(width - 40, 49, [f"{s // 60:02}:{s % 60:02}" for s in seconds], "end")
    labels(40, height - 32, _annotations(frames))
    labels(
        width - 40,
        height - 32,
        [f"Ball: {TEAMS[f.owner[0]]}{f.owner[1]}" if f.owner else "Free ball" for f in frames],
        "end",
    )

    # Duplicate a timestamp to jump at kick-off without interpolating across the field.
    indices, keys, trails = [], [], []
    balls = [_point(f.ball) for f in frames]
    start = 0
    for i, f in enumerate(frames):
        # A scoring frame can show either the shot on the line or the reset world.
        scored = i and (
            f.score != frames[i - 1].score
            or any(e.kind == "goal" for e in f.events)
            or abs(frames[i - 1].ball[0]) >= HALF_X
        )
        if scored and abs(f.ball[0]) < HALF_X:
            indices.append(i - 1)
            keys.append(times[i])
            start = i
        indices.append(i)
        keys.append(times[i])
        trails.append(" ".join(balls[max(start, j)] for j in range(i - 5, i + 1)))
    indices.append(len(frames) - 1)
    keys.append("1")
    key_times = ";".join(keys)

    def motion(node: Element, points: list[str], trail: bool = False) -> None:
        if trail:
            node.set("points", points[0])
        else:
            node.set("transform", f"translate({points[0]})")
        if all(p == points[0] for p in points):
            return
        animator = SubElement(
            node,
            "animate" if trail else "animateTransform",
            timing,
            attributeName="points" if trail else "transform",
            values=";".join(points[i] for i in indices),
        )
        if not trail:
            animator.set("type", "translate")
        if len(indices) != ticks + 1 or len(frames) != ticks:
            animator.set("keyTimes", key_times)

    motion(
        SubElement(
            pitch,
            "polyline",
            fill="none",
            stroke="#ffdc81",
            **{"stroke-width": "5", "stroke-linecap": "round"},
        ),
        trails,
        trail=True,
    )
    for team, color in enumerate(COLORS):
        for player in range(N):
            marker = SubElement(pitch, "g", id=f"{TEAMS[team]}{player}")
            motion(marker, [_point(f.pos[team][player]) for f in frames])
            SubElement(marker, "circle", r=str(ROBOT_R * SCALE), fill=color, stroke="#10222b")
            SubElement(
                marker,
                "text",
                y="6",
                fill="#10222b",
                **{"font-size": "17", "font-weight": "bold", "text-anchor": "middle"},
            ).text = f"{TEAMS[team]}{player}"
    ball = SubElement(
        pitch, "circle", id="ball", r=str(BALL_R * SCALE), stroke="#10222b", **{"stroke-width": "2"}
    )
    motion(ball, balls)
    ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
