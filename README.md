# Robot football | 3v3 self-play

[Watch the scripted match](examples/match.svg) · [Inspect the trajectory](examples/match.json) · [Experiment configuration](configs/selfplay.toml)

Six robots play on a 12 × 8 m enclosed pitch. Each controller sees a ball tracker, its own state and nearby robots. During learning, a separate critic can see the whole pitch. The simulator, scripted opponents and replay exporter run with NumPy alone.

![Thirty seconds of scripted play. Team A in blue attacks right. Team B in coral attacks left.](examples/match.svg)

Open the SVG directly in a browser if your viewer shows a still. At 3.7 s the blue keeper A0 kicks diagonally out of a crowded corner. At 4.0 s A1 receives the ball and kicks on the next tick. Blue wins this seed 5–1, completing two of four inferred pass attempts. Both teams are scripted. No policy has been trained or evaluated for learned cooperation.

## Reproduce and inspect

Use `uv` from the repository root, with Python 3.11+ (tested with 3.12). No server, rendering engine or weights are needed.

```sh
uv run --locked python -m robocup demo --home shape --away chase --seed 7 --steps 300
uv run --locked python -m robocup inspect runs/demo/match.json
uv run --locked python -m robocup inspect runs/demo/match.json --step 40 --svg runs/demo/receive.svg
uv run --locked python -m robocup evaluate --policy shape --opponents chase shape --seeds 1 --steps 80
```

`demo` writes `match.json` and a looping `match.svg` under `--out` (default `runs/demo`, replaced on rerun). `inspect` lists kicks, goals, pass attempts, completions and interceptions. Add `--touches` for physical contacts. `--step` selects an exact frame with positions, score, ownership and events. Without `--step`, `--svg` re-exports the entire recording. Frame zero is the initial state; `step × 0.1` gives match seconds. JSON stores coordinates in metres, independent of SVG interpolation. A goal frame shows the ball on the line, followed by a cut to the next play.

| Policy | Behavior |
| --- | --- |
| `shape` | Player 0 guards the goal. Field players estimate an intercept; the farther one moves into space. The kicker compares shooting lanes and can feed an open teammate. |
| `chase` | All robots run at the ball and try to shoot straight at goal. |
| `idle` | Zero motor and kick commands; useful for testing contacts. |

Choose `--scenario kickoff`, `passing`, `breakaway` or `random` for either `demo` or `evaluate`. A seed controls placement, reflections, the starting side and subsequent kickoffs. `passing` and `breakaway` use fixed formations with randomized sides and reflections. `random` spreads non-overlapping robots over the pitch. The same initial world is used twice per evaluation seed, swapping which team the candidate controls.

## Simulator API

```python
import numpy as np
from robocup.env import Match, MatchConfig
from robocup.policies import shape, chase

game = Match(MatchConfig(steps=300, scenario="kickoff"), seed=7)
while True:
    local = game.observe()                  # [2, 3, 44]
    central = game.state(0)                 # [40], critic only
    actions = np.stack([shape(local[0]), chase(local[1])])
    result = game.step(actions)             # simultaneous commands
    if result.done:
        break
print(game.score, game.metrics(0))
local = game.reset(seed=7)
```

Team 0 (A) attacks world +x and team 1 (B) attacks −x. Both receive observations and emit actions in a frame rotated so they attack +x. Each actor consumes one row:

| Indices | Meaning |
| --- | --- |
| `0:8` | Position divided by pitch half-extents, velocity divided by 2.5, cooldown fraction and one-hot player ID |
| `8:14` | Ball position, velocity divided by 7.5, remaining time fraction and `tanh(goal_difference / 3)` |
| `14:44` | Two teammates (skip self), then three opponents, in player order. Each slot: visible flag, relative xy divided by 5, normalized velocity xy, cooldown. Beyond 5 m all six values are zero. |

`game.state(team)` includes all friendly and opposing poses, velocities, cooldowns, ball, clock, score difference and pending pass information. The actor never receives this vector. `step` returns team rewards, terminal flag, events, owner and the mutable post-step world. Copy positions when retaining frames. Take the next decision from `game.observe()` to pick up any restart.

### Dynamics and match rules

- Every 100 ms, each robot sends four finite numbers in `[-1, 1]`: desired planar velocity xy and kick xy. Each vector is capped at unit length. Omnidirectional discs accelerate at up to 10 m/s² toward a 2.5 m/s speed limit.
- A kick needs magnitude ≥ 0.55 and center distance ≤ 0.48 m at tick start. It sets ball velocity to the capped vector times 7.5 m/s and blocks the next six ticks. Closest eligible robot wins, then strongest; an exact tie cancels the kick.
- Ten 10 ms substeps resolve contacts between robots (radius 0.22 m), the ball (0.10 m), posts and boards. Robot-to-ball mass ratio is 4:1. Robot collisions are inelastic. Ball restitution is 0.5 against robots and 0.8 against boards; free velocity decays exponentially at 0.65/s.
- The ball center must cross an end line with the entire ball fitting between the posts (2.5 m opening). Own goals count for the opposing side. After each goal the conceding team starts nearer the center. Play ends at the time limit, and draws stand. There are no fouls, offsides or out-of-bounds stoppages.

### What counts as a pass?

Only a **fired kick** can start an attempt. Its ray must pass within 0.5 m of a teammate whose projected distance is between 0.9 m and `6 × capped power` metres. The nearest such teammate is the target. Goal-bound shots are excluded. This is an inference from aim; a kick can be misclassified, especially on a deflection.

Within 15 ticks, the target must be the next receiver through physical contact, a kick or exclusive control. The kicker's own contact on the firing tick is ignored. Another teammate cancels the attempt; an opponent intercepts it. Goals and expiry clear pending attempts. An incidental touch alone earns no passing credit.

Possession counts ticks with exactly one robot in kick range, including robots on cooldown. Contested and loose balls are unowned, so team fractions can sum to less than one. `touch` counts contact episodes within ticks; sustained contact can be counted again next tick. Evaluation reports per-match means, win and draw rates, goals for and against, goal difference, returns, kicks, touches, interceptions, possession and passes. Accuracy pools completions over attempts and is zero for no attempts.

The shared team reward is zero-sum. From A's perspective: `goals_for − goals_against + progress × Δball_x / 12 + pass_bonus × (completions_for − completions_against)` per step, excluding kickoff displacement. Set both shaping weights to zero for goal-only rewards. Measure outcomes separately: a shaping bonus can encourage passing without improving scoring.

## MAPPO

The optional CPU PyTorch implementation uses one shared two-layer actor, a learned diagonal Gaussian scale and a tanh transform with a stable log-Jacobian. A separate MLP predicts one centralized team value per timestep. Rollouts store pre-tanh actions and old log probabilities. GAE stops at match boundaries; goals continue the same episode. PPO normalizes team advantages, clips per-player ratios and value changes, estimates bounded-action entropy by sampling, and clips gradient norms. Minibatches shuffle timesteps while keeping teammates together.

The [default config](configs/selfplay.toml) alternates sides across four complete matches per iteration. Each match samples a frozen opponent uniformly from the pool with probability 0.7, otherwise `shape` or `chase`. The pool starts with the initial network, adds a snapshot every five iterations and keeps the newest eight. Opponents and evaluation use deterministic actor means. Every ten iterations, evaluation plays both sides against both fixed policies on three held-out seeds. JSON lines include opponent IDs, match metrics, losses, entropy, approximate KL, clip fraction and gradient norm.

### Future training and inference

These commands are for a future experiment. The optimizer loop and learning performance have not been exercised.

```sh
uv run --locked --extra rl python -m robocup.train --config configs/selfplay.toml --until 100 --out runs/selfplay/latest.pt
uv run --locked --extra rl python -m robocup.train --resume runs/selfplay/latest.pt --until 200
uv run --locked --extra rl python -m robocup evaluate --policy runs/selfplay/latest.pt --seed 1000000 --seeds 3
uv run --locked --extra rl python -m robocup demo --home runs/selfplay/latest.pt --away shape --out runs/inspection
```

`--until` is the total iteration count. After each completed iteration an atomic replacement saves the model, Adam state, pool, config, iteration, opponent/seed generator and CPU Torch RNG. Resume uses the embedded config and continues at a match boundary. Supply another `--out` to preserve the original checkpoint. Only load trusted local files. The simulator uses dedicated NumPy generators; reproduce runs with the same software and hardware. Bitwise agreement across platforms is not guaranteed.

### Focused checks

```sh
uv run --locked --extra rl pytest -q tests/test_physics.py tests/test_env.py tests/test_replay.py tests/test_mappo.py tests/test_checkpoint.py
uv run --locked --extra rl ty check robocup tests
uv run --locked ruff check robocup tests
uv run --locked ruff format --check robocup tests
```

The learning checks use synthetic tensors and an untrained checkpoint. They do not fit a model, backpropagate or update parameters. This is a planar research environment with ideal tracking and simplified contact physics. It is not a hardware controller or an implementation of an official competition ruleset.
