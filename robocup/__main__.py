"""Run, record and inspect a scripted or checkpoint match."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .env import SCENARIOS, Match, MatchConfig, Transition, possession
from .evaluation import evaluate, play
from .policies import BASELINES, Policy
from .replay import Frame, load_replay, save_replay, write_svg
from .types import DT


def resolve(name: str) -> Policy:
    if name in BASELINES:
        return BASELINES[name]
    if not Path(name).is_file():
        raise ValueError(f"expected a checkpoint or one of {', '.join(BASELINES)}")
    from .train import load_policy

    return load_policy(Path(name))


def demo(args: argparse.Namespace) -> None:
    config = MatchConfig(args.steps, args.scenario)
    game = Match(config, args.seed)
    w = game.world
    frames = [Frame(0, w.pos.tolist(), w.ball.tolist(), game.score.copy(), [], possession(w))]

    def record(game: Match, result: Transition) -> None:
        w = result.world
        frames.append(
            Frame(
                game.tick,
                w.pos.tolist(),
                w.ball.tolist(),
                game.score.copy(),
                result.events,
                result.owner,
            )
        )

    play(game, resolve(args.home), resolve(args.away), record)
    metadata = {
        "seed": args.seed,
        "config": asdict(config),
        "teams": [args.home, args.away],
        "metrics": [game.metrics(i) for i in (0, 1)],
    }
    args.out.mkdir(exist_ok=True, parents=True)
    save_replay(args.out / "match.json", frames, metadata)
    write_svg(args.out / "match.svg", frames)
    print(json.dumps(metadata, indent=2))
    print(f"Replay: {args.out / 'match.svg'}")


def inspect(args: argparse.Namespace) -> None:
    frames, metadata = load_replay(args.path)
    if args.step is not None:
        if not 0 <= args.step < len(frames):
            raise ValueError(f"step must be between 0 and {len(frames) - 1}")
        frames = [frames[args.step]]
        print(json.dumps(asdict(frames[0]), indent=2))
    else:
        print(json.dumps(metadata, indent=2))
        for frame in frames:
            for e in frame.events:
                if e.kind == "touch" and not args.touches:
                    continue
                player = "" if e.player < 0 else f" #{e.player}"
                target = "" if e.target < 0 else f" -> #{e.target}"
                print(
                    f"{frame.step:4d} {frame.step * DT:5.1f}s  team {e.team}{player}  {e.kind}{target}"
                )
    if args.svg:
        write_svg(args.svg, frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("demo", help="record a match as JSON and animated SVG")
    run.add_argument("--home", default="shape", help="baseline or checkpoint path")
    run.add_argument("--away", default="chase", help="baseline or checkpoint path")
    run.add_argument("--out", type=Path, default=Path("runs/demo"))
    test = commands.add_parser("evaluate", help="play both sides against fixed baselines")
    test.add_argument("--policy", default="shape", help="baseline or checkpoint path")
    test.add_argument("--opponents", nargs="+", choices=BASELINES, default=["chase", "shape"])
    test.add_argument("--seeds", type=int, default=3)
    for sub in (run, test):
        sub.add_argument("--steps", type=int, default=300)
        sub.add_argument("--seed", type=int, default=7)
        sub.add_argument("--scenario", choices=SCENARIOS, default="kickoff")
    replay = commands.add_parser("inspect", help="read event timeline or one frame")
    replay.add_argument("path", type=Path)
    replay.add_argument("--step", type=int)
    replay.add_argument("--touches", action="store_true")
    replay.add_argument("--svg", type=Path, help="export this selection")
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo(args)
        elif args.command == "inspect":
            inspect(args)
        else:
            results = evaluate(
                resolve(args.policy),
                MatchConfig(args.steps, args.scenario),
                range(args.seed, args.seed + args.seeds),
                args.opponents,
            )
            print(json.dumps(results, indent=2))
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
