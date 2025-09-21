"""Training utilities orchestrating multiple Q-learning drones."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List

from .config import (
    DEFAULT_GRID,
    DEFAULT_LEARNING,
    DEFAULT_SIMULATION,
    GridSettings,
    LearningSettings,
    SimulationSettings,
)
from .drone import QLearningDrone, share_q_tables
from .grid import ACTION_VECTORS, GridPoint, GridWorld


@dataclass
class TrainingStats:
    total_steps: int = 0
    episodes_completed: int = 0
    last_rewards: List[float] = field(default_factory=list)
    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)


class DroneTrainer:
    """Coordinates multiple drones learning in parallel."""

    def __init__(
        self,
        grid_settings: GridSettings = DEFAULT_GRID,
        learning_settings: LearningSettings = DEFAULT_LEARNING,
        simulation_settings: SimulationSettings = DEFAULT_SIMULATION,
    ) -> None:
        self.grid_settings = grid_settings
        self.learning_settings = learning_settings
        self.simulation_settings = simulation_settings
        self.base_world = GridWorld(settings=self.grid_settings, rewards=self.learning_settings)
        self.template_obstacles = set(self.base_world.obstacles or set())
        self.drones: List[QLearningDrone] = []
        self._steps_in_episode: List[int] = []
        self._episode_rewards: List[float] = []
        self.stats = TrainingStats(last_rewards=[0.0])
        self.configure_drones(1)

    # ------------------------------------------------------------------
    # Drone fleet management
    # ------------------------------------------------------------------
    def configure_drones(self, count: int) -> None:
        capped = max(1, min(count, self.simulation_settings.max_parallel_drones))
        if capped == len(self.drones) and self.drones:
            return
        self.drones = []
        self._steps_in_episode = []
        self._episode_rewards = []
        self.stats = TrainingStats(
            total_steps=0,
            episodes_completed=0,
            last_rewards=[0.0 for _ in range(capped)],
        )
        for idx in range(capped):
            world = GridWorld(
                settings=self.grid_settings,
                rewards=self.learning_settings,
                obstacles=set(self.template_obstacles),
            )
            drone = QLearningDrone(env=world, settings=self.learning_settings, rng=random.Random(idx))
            self.drones.append(drone)
            self._steps_in_episode.append(0)
            self._episode_rewards.append(0.0)

    def get_primary_drone(self) -> QLearningDrone:
        return self.drones[0]

    # ------------------------------------------------------------------
    # Training loops
    # ------------------------------------------------------------------
    def train_step(self) -> List[Dict[str, object]]:
        """Advance the simulation by one step for every drone."""
        logs: List[Dict[str, object]] = []
        for idx, drone in enumerate(self.drones):
            info = drone.step()
            self.stats.last_rewards[idx] = info["reward"]
            self._episode_rewards[idx] += info["reward"]
            self._steps_in_episode[idx] += 1
            logs.append(info)
            if info["done"] or self._steps_in_episode[idx] >= self.simulation_settings.max_steps_per_episode:
                # Record episode completion
                self.stats.episode_rewards.append(self._episode_rewards[idx])
                self.stats.episode_lengths.append(self._steps_in_episode[idx])
                self.stats.episodes_completed += 1
                # Reset for new episode
                drone.start_new_episode()
                self._steps_in_episode[idx] = 0
                self._episode_rewards[idx] = 0.0
        share_q_tables(self.drones)
        self.stats.total_steps += len(self.drones)
        return logs

    def train_for_steps(self, steps: int) -> None:
        for _ in range(max(0, steps)):
            self.train_step()

    def reset(self) -> None:
        for idx, drone in enumerate(self.drones):
            drone.start_new_episode()
            self._steps_in_episode[idx] = 0
        self.stats = TrainingStats(
            total_steps=0,
            episodes_completed=0,
            last_rewards=[0.0 for _ in self.drones],
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    def greedy_path(self) -> List[GridPoint]:
        """Compute a greedy path from the primary drone's policy."""
        drone = self.get_primary_drone()
        current = self.grid_settings.start
        path: List[GridPoint] = [current]
        visited = {current}
        max_hops = self.grid_settings.rows * self.grid_settings.cols
        for _ in range(max_hops):
            if current == self.grid_settings.goal:
                break
            simple_state = (current[0], current[1])
            action = drone.best_action(simple_state)
            dr, dc, dl = ACTION_VECTORS[action]
            next_pos = (current[0] + dr, current[1] + dc, current[2] + dl)

            # Check bounds and obstacles
            if not drone.env._is_within_bounds(next_pos):
                break
            if next_pos in drone.env.obstacles:
                break
            if next_pos in visited:
                break

            current = next_pos
            path.append(current)
            visited.add(current)
        return path

    def current_primary_state(self) -> GridPoint:
        simple_state = self.get_primary_drone().state
        return (simple_state[0], simple_state[1], 0)

    def exploration_rates(self) -> List[float]:
        return [drone.epsilon for drone in self.drones]
