"""Configuration objects for the drone Q-learning simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

GridPoint = Tuple[int, int]


@dataclass(frozen=True)
class GridSettings:
    """Static configuration for the grid world."""

    rows: int = 10
    cols: int = 10
    start: GridPoint = (0, 0)
    goal: GridPoint = (9, 9)
    obstacle_count: int = 12
    random_seed: int = 7


@dataclass(frozen=True)
class LearningSettings:
    """Parameters governing the Q-learning agents."""

    learning_rate: float = 0.1
    discount_factor: float = 0.9
    exploration_rate: float = 0.2
    exploration_decay: float = 0.995
    min_exploration: float = 0.05
    reward_step: float = -1.0
    reward_goal: float = 25.0
    reward_obstacle: float = -10.0


@dataclass(frozen=True)
class SimulationSettings:
    """High level configuration for training runs."""

    max_steps_per_episode: int = 200
    episodes_per_train_call: int = 1
    max_parallel_drones: int = 5
    playback_delay_ms: int = 80


DEFAULT_GRID = GridSettings()
DEFAULT_LEARNING = LearningSettings()
DEFAULT_SIMULATION = SimulationSettings()
