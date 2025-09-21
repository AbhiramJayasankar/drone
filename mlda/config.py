"""Configuration objects for the drone Q-learning simulation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

GridPoint = Tuple[int, int, int]
SimpleState = Tuple[int, int]  # Just (row, col) for 2D


@dataclass(frozen=True)
class GridSettings:
    """Static configuration for the 2D grid world."""

    rows: int = 20
    cols: int = 20
    layers: int = 1
    start: GridPoint = (0, 0, 0)
    goal: GridPoint = (17, 10, 0)
    obstacle_count: int = 7
    random_seed: int = 11


@dataclass(frozen=True)
class LearningSettings:
    """Parameters governing the Q-learning agents."""

    learning_rate: float = 0.8
    discount_factor: float = 0.95
    exploration_rate: float = 0.9
    exploration_decay: float = 0.995
    min_exploration: float = 0.05
    reward_step: float = -0.1
    reward_goal: float = 1000.0
    reward_obstacle: float = -50.0
    action_failure_rate: float = 0.0  # Start without stochasticity


@dataclass(frozen=True)
class SimulationSettings:
    """High level configuration for training runs."""

    max_steps_per_episode: int = 1000
    episodes_per_train_call: int = 1
    max_parallel_drones: int = 5
    playback_delay_ms: int = 80


DEFAULT_GRID = GridSettings()
DEFAULT_LEARNING = LearningSettings()
DEFAULT_SIMULATION = SimulationSettings()
