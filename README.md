# Robot football | 3v3 self-play

[Watch the scripted match](examples/match.svg) · [League results](examples/league/report.json) · [Experiment configuration](configs/selfplay.toml)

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

## Resumable league

`league` plays every distinct pair in both directions on each seed. All matchups share the same consecutive seeds, so changing the worker count, input order or roster cannot change a fixture's initial world. For three policies and two seeds there are `3 × 2 × 2 = 12` games. Here is a deliberate stop after five, followed by a two-worker restart:

```sh
uv run --locked python -m robocup league --policies shape chase idle --seed 7 --seeds 2 --steps 70 --out runs/mini --limit 5
uv run --locked python -m robocup league --policies shape chase idle --seed 7 --seeds 2 --steps 70 --out runs/mini --workers 2
uv run --locked python -m robocup inspect runs/mini/games/7.shape.chase.json --svg runs/mini/game.svg
```

The Python entry point is `robocup.league.run_league(out, policies, config, seeds, *, workers=1, limit=None, repair=False)`. Pass a `Path`, policy strings, `MatchConfig` and distinct integer seeds. Guard a multiprocessing script with `if __name__ == "__main__":`. Choose 1–4 local workers. A single worker or one remaining fixture runs inline. Each worker has at most one outstanding game and caches up to eight policies. Replay memory scales with match length and worker count; standings retain per-game metrics. Process startup and replay I/O can dominate short games.

**Persistence.** Use a dedicated local POSIX directory with `flock`, atomic rename and directory sync. A single coordinator locks the directory and atomically commits each checksummed trajectory. The [manifest](examples/league/manifest.json) fixes seeds, labels, policy digests, match parameters, engine source and runtime versions. Rerun with the same inputs after interruption: completed games are validated against their fixture, starting world, score and event-derived metrics. Missing games run again. An invalid game stops the run; `--repair` explicitly replays damaged files. Fix file permissions or nonregular paths directly. A changed manifest requires a new output directory. Only a complete schedule produces `report.json`. The checks protect against accidental corruption; they neither authenticate files nor prove that every coordinate follows the physics.

**Reading the [sample report](examples/league/report.json).** `head_to_head[policy][opponent]` gives W/D/L, 3/1/0 points, team metrics and per-seed means. `point_margin` is points earned minus opponent points, per game. Standard errors are the sample standard deviation of the paired means divided by √(seed count); team totals group all opponents sharing that seed. One seed yields `null`. `dominance.cycles` lists observed cycles without decisive shortcuts, so an aggregate points leader can still have a losing matchup.

In the included two-seed run `shape` beat `chase` 1–0 in all four games and completed three of five inferred passes. `chase` beat `idle` by 2.0 and 2.5 goals per game on the two respective seeds (paired standard error 0.25). No cycle appeared. Two seeds and seven-second games provide little evidence about longer matches or unseen starts, even when the measured error is zero.

**One possession, two attempts.** In [seed 7, shape at home](examples/league/games/7.shape.chase.json), A2 kicks toward A1 at tick 34. Keeper A0 gains control at 36, cancelling the original attempt. A0 redirects at 37 and A1 receives at 40. A1 kicks at 41; no other player touches the ball before it crosses the line at 66. [Swapping sides](examples/league/games/7.chase.shape.json) gives the same winning policy a different route: B2 takes possession at tick 55 and scores at 57 without a completed pass.

### Checkpoint entrants

Use `label=path.pt` for the current actor or `label=path.pt@iteration` for a retained pool entry. For example, after the 100-iteration run below:

```sh
uv run --locked --extra rl python -m robocup league --policies shape chase latest=runs/selfplay/latest.pt earlier=runs/selfplay/latest.pt@95 --seed 1000000 --seeds 3 --out runs/checkpoint-league
```

Identity uses the deterministic actor tensors and implementation, independent of file location, optimizer state and checkpoint serialization. Duplicate actors, missing snapshots and changed weights under the same label are rejected. Use immutable trusted checkpoints and separate evaluation seeds. ZIP checkpoints are memory-mapped during inference loading; never truncate an input in place. Each cached inference policy retains just its actor. League reports never feed the training sampler.

The included replays and report predate the performance changes. Inspect them directly, or use a fresh `--out` for a new league. Source fingerprints intentionally prevent continuing a league across changes to the simulator or policies.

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
- Before solving contacts, the simulator bounds each body's travel along each axis. If every pair stays separated and all bodies remain inside the boards, only movement and drag run for those ten substeps. Crowded ticks still pay for the bound and the full solver.
- The ball center must cross an end line with the entire ball fitting between the posts (2.5 m opening). Own goals count for the opposing side. After each goal the conceding team starts nearer the center. Play ends at the time limit, and draws stand. There are no fouls, offsides or out-of-bounds stoppages.

### What counts as a pass?

Only a **fired kick** can start an attempt. Its ray must pass within 0.5 m of a teammate whose projected distance is between 0.9 m and `6 × capped power` metres. The nearest such teammate is the target. Goal-bound shots are excluded. This is an inference from aim; a kick can be misclassified, especially on a deflection.

Within 15 ticks, the target must be the next receiver through physical contact, a kick or exclusive control. The kicker's own contact on the firing tick is ignored. Another teammate cancels the attempt; an opponent intercepts it. Goals and expiry clear pending attempts. An incidental touch alone earns no passing credit.

Possession counts ticks with exactly one robot in kick range, including robots on cooldown. Contested and loose balls are unowned, so team fractions can sum to less than one. `touch` counts contact episodes within ticks; sustained contact can be counted again next tick. Evaluation reports per-match means, win and draw rates, goals for and against, goal difference, returns, kicks, touches, interceptions, possession and passes. Accuracy pools completions over attempts and is zero for no attempts.

The shared team reward is zero-sum. From A's perspective: `goals_for − goals_against + progress × Δball_x / 12 + pass_bonus × (completions_for − completions_against)` per step, excluding kickoff displacement. Set both shaping weights to zero for goal-only rewards. Measure outcomes separately: a shaping bonus can encourage passing without improving scoring.

## MAPPO

The optional CPU PyTorch implementation uses one shared two-layer actor, a learned diagonal Gaussian scale and a tanh transform with a stable log-Jacobian. A separate MLP predicts one centralized team value per timestep. Rollouts store pre-tanh actions and old log probabilities. GAE stops at match boundaries; goals continue the same episode. PPO normalizes team advantages, clips per-player ratios and value changes, estimates bounded-action entropy by sampling, and clips gradient norms. Minibatches shuffle timesteps while keeping teammates together.

The simulator builds all six local observations together in float64. The learner acts on three robots at once and stores a fixed float32 rollout of `matches × steps` ticks, plus boolean terminal masks. Collection stays sequential across matches because the opponent sampler can change after each one. GAE processes one column per match, then returns to match-major order for PPO. Frozen networks and the evaluated learner use the actor mean directly. Neither collection nor periodic evaluation records replays.

The [default config](configs/selfplay.toml) alternates sides across four complete matches per iteration. With probability 0.7 the opponent comes from the frozen pool; otherwise it is `shape` or `chase`. The pool starts with the initial network, adds a snapshot every five iterations and keeps the newest eight. Opponents and evaluation use deterministic actor means. Every ten iterations, evaluation plays both sides against both fixed policies on three held-out seeds. JSON lines include opponent IDs, match metrics, losses, entropy, approximate KL, clip fraction and gradient norm.

`sampling = "uniform"` preserves the original random stream. For a new run, set `sampling = "performance"` to allocate 80% of the self-play distribution proportionally to `(1 + losses + 0.5 × draws) / (1 + games)` and spread 20% uniformly. Results are from the learner's perspective over the last 16 completed training games per active snapshot. The prior gives unseen opponents full weight; the uniform floor retains easier opponents. This may oversample unbeatable opponents. Held-out seeds (`seed >= eval_seed`), unfinished games and scripted opponents never contribute. Eviction drops the history. `sampling.next` reports recent W/D/L and probabilities conditional on self-play. Checkpoints preserve histories, mode and RNG; legacy checkpoints resume uniformly with empty histories.

### Future training and inference

**Untested performance pass.** The changes have had source and diff review only. There are no timings or training results. Before a long run, compare seeded trajectories with the saved replay, then compare a resumed run against an uninterrupted run with identical settings. Check the next opponent IDs, losses, model tensors and Adam moments. Measure collection, evaluation and checkpoint I/O separately.

```sh
uv run --locked --extra rl python -m robocup.train --config configs/selfplay.toml --until 100 --out runs/selfplay/latest.pt
uv run --locked --extra rl python -m robocup.train --resume runs/selfplay/latest.pt --until 200
uv run --locked --extra rl python -m robocup evaluate --policy runs/selfplay/latest.pt --seed 1000000 --seeds 3
uv run --locked --extra rl python -m robocup demo --home runs/selfplay/latest.pt --away shape --out runs/inspection
```

`--until` is the total iteration count. The CLI serializes the report and checks learner parameters and Adam state before replacing the checkpoint. Each save writes and syncs a temporary file in the output directory, renames it and syncs the directory on POSIX. Use a regular file and leave room for both copies. Resume reads the version 1 model, Adam state, frozen pool, sampler, config, iteration, opponent/seed generator and CPU Torch RNG. Supply another `--out` to preserve the original. The simulator uses dedicated NumPy generators; reproduce runs with the same software and hardware. Bitwise agreement across platforms is not guaranteed.

### Focused checks

```sh
uv run --locked --extra rl pytest -q tests/test_physics.py tests/test_env.py tests/test_replay.py tests/test_mappo.py tests/test_checkpoint.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run --locked --extra rl pytest -q tests/test_league.py tests/test_standings.py tests/test_sampling.py
uv run --locked --extra rl ty check robocup tests
uv run --locked ruff check robocup tests
uv run --locked ruff format --check robocup tests
```

The learning checks use synthetic tensors and an untrained checkpoint. They do not fit a model, backpropagate or update parameters. This is a planar research environment with ideal tracking and simplified contact physics. It is not a hardware controller or an implementation of an official competition ruleset.
