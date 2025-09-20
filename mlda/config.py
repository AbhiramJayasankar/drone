"""Configuration objects for the drone Q-learning simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

GridPoint = Tuple[int, int, int]


@dataclass(frozen=True)
class GridSettings:
    """Static configuration for the 3D grid world."""

    rows: int = 10
    cols: int = 10
    layers: int = 2
    start: GridPoint = (0, 0, 0)
    goal: GridPoint = (9, 9, 1)
    obstacle_count: int = 32
    random_seed: int = 11


@dataclass(frozen=True)
class LearningSettings:
    """Parameters governing the Q-learning agents."""

    learning_rate: float = 0.2
    discount_factor: float = 0.92
    exploration_rate: float = 0.3
    exploration_decay: float = 0.994
    min_exploration: float = 0.05
    reward_step: float = -0.5
    reward_goal: float = 50.0
    reward_obstacle: float = -15.0


@dataclass(frozen=True)
class SimulationSettings:
    """High level configuration for training runs."""

    max_steps_per_episode: int = 300
    episodes_per_train_call: int = 1
    max_parallel_drones: int = 5
    playback_delay_ms: int = 80


DEFAULT_GRID = GridSettings()
DEFAULT_LEARNING = LearningSettings()
DEFAULT_SIMULATION = SimulationSettings()
