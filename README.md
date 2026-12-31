# RoboCup

Six robots play 3v3 football on a 12 by 8 m enclosed pitch. Each robot acts from local observations, while a centralized critic sees the full pitch during MAPPO self-play. The simulator, scripted opponents, resumable paired league, and SVG replay exporter run with NumPy alone.

![Thirty seconds of scripted play. Team A in blue attacks right. Team B in coral attacks left.](examples/match.svg)

Open [examples/match.svg](examples/match.svg) directly in a browser if your viewer shows a static frame. Both teams above are scripted (`shape` in blue beats `chase` in coral 5 to 1 on seed 7, completing 2 of 4 inferred passes). No trained weights ship with the repository yet.

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
uv run --locked python -m robocup demo --home shape --away chase --seed 7 --steps 300
uv run --locked python -m robocup inspect runs/demo/match.json
uv run --locked python -m robocup inspect runs/demo/match.json --step 40 --svg runs/demo/receive.svg
uv run --locked python -m robocup evaluate --policy shape --opponents chase shape --seeds 1 --steps 80
```

`demo` writes `match.json` and a looping `match.svg` under `runs/demo`. `inspect` lists kicks, goals, pass attempts, completions, and interceptions. Pass `--scenario kickoff`, `passing`, `breakaway`, or `random` to change the starting layout.

| Policy | Behavior |
|---|---|
| `shape` | Player 0 guards the goal, field players intercept or move into open space, and kickers can pass to an open teammate. |
| `chase` | Every robot runs straight at the ball and shoots toward goal. |
| `idle` | Zero motor and kick commands, used for contact checks. |

## Paired league

`league` plays every distinct pair in both directions on shared seeds and supports interrupting and resuming from disk ([sample report](examples/league/report.json)).

```sh
uv run --locked python -m robocup league --policies shape chase idle --seed 7 --seeds 2 --steps 70 --out runs/mini --limit 5
uv run --locked python -m robocup league --policies shape chase idle --seed 7 --seeds 2 --steps 70 --out runs/mini --workers 2
```

In the included two-seed league (recorded before the latest optimization pass), `shape` beat `chase` 1 to 0 in all four games and completed 3 of 5 inferred passes. `chase` beat `idle` by 2.0 and 2.5 goals per game (paired standard error 0.25). Trained checkpoints can join the same league with `label=path.pt` or `label=path.pt@iteration`.

## Python API

```python
import numpy as np
from robocup.env import Match, MatchConfig
from robocup.policies import shape, chase

game = Match(MatchConfig(steps=300, scenario="kickoff"), seed=7)
while True:
    local = game.observe()   # [2, 3, 44]
    central = game.state(0)  # [40], critic only
    actions = np.stack([shape(local[0]), chase(local[1])])
    result = game.step(actions)
    if result.done:
        break
print(game.score, game.metrics(0))
```

## Training

The optional `rl` extra adds CPU PyTorch MAPPO with a shared actor, centralized team critic, and a frozen opponent pool configured in [configs/selfplay.toml](configs/selfplay.toml). Set `sampling = "performance"` to weight harder opponents in the pool instead of sampling uniformly.

```sh
uv run --locked --extra rl python -m robocup.train --config configs/selfplay.toml --until 100 --out runs/selfplay/latest.pt
uv run --locked --extra rl python -m robocup.train --resume runs/selfplay/latest.pt --until 200
uv run --locked --extra rl python -m robocup evaluate --policy runs/selfplay/latest.pt --seed 1000000 --seeds 3
```

## How it works

- **Physics ([robocup/physics.py](robocup/physics.py)).** Robots send desired velocity and kick vectors at 10 Hz. Ten 10 ms substeps resolve disc collisions, wall rebounds, and kick cooldowns.
- **Observations ([robocup/env.py](robocup/env.py)).** Both teams act in an attacker-aligned frame. Each actor sees a 44-value vector with ball state and nearby robots within 5 m; `game.state(team)` gives the critic the full 40-value pitch state.
- **Pass attribution.** A fired kick aimed within 0.5 m of an open teammate starts a pass attempt. It completes if that teammate receives the ball within 15 ticks without an opponent touch or goal-bound shot.
- **Checks.** Run `uv run --locked --extra rl pytest -q` plus `ruff` and `ty`. Learning tests use synthetic tensors and do not train.

## Limits

- No policy has been trained yet, so learned self-play cooperation is unmeasured.
- The latest optimization and checkpoint-resume pass was reviewed in source only and still needs runtime verification before long training runs.
- This is a planar simulator with ideal tracking and simplified contact physics, not a hardware controller or official competition ruleset.
