"""Shared pitch geometry and simulator data contracts. Distances in metres, time in seconds."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
N = 3
HALF_X, HALF_Y, GOAL = 6.0, 4.0, 1.25  # GOAL is half the opening
ROBOT_R, BALL_R = 0.22, 0.10
SPEED, KICK_SPEED, REACH = 2.5, 7.5, 0.48
DT = 0.1
COOLDOWN = 6


@dataclass
class World:
    pos: Array  # (2,3,2) world xy. Team 0 attacks +x, team 1 attacks -x
    vel: Array
    ball: Array  # (2,)
    ball_vel: Array
    cooldown: NDArray[np.int64]  # (2,3), remaining steps


@dataclass(frozen=True)
class Event:
    kind: str  # kick, touch, goal, pass_attempt, pass_complete, interception
    team: int
    player: int = -1
    target: int = -1
