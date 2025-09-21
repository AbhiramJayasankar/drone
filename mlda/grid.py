"""Grid world environment used by the drone simulation."""
from __future__ import annotations

from collections import deque
import random
from dataclasses import dataclass, field
from typing import Deque, Dict, FrozenSet, Iterable, Optional, Sequence, Set, Tuple

from .config import DEFAULT_GRID, DEFAULT_LEARNING, GridPoint, GridSettings, LearningSettings

Action = int

ACTION_VECTORS: Dict[Action, Tuple[int, int, int]] = {
    0: (-1, 0, 0),  # north
    1: (1, 0, 0),   # south
    2: (0, -1, 0),  # west
    3: (0, 1, 0),   # east
}

ACTION_NAMES = {
    0: "north",
    1: "south",
    2: "west",
    3: "east",
}


@dataclass(frozen=True)
class GridSnapshot:
    """Immutable view of the grid layout for rendering."""

    rows: int
    cols: int
    layers: int
    start: GridPoint
    goal: GridPoint
    obstacles: FrozenSet[GridPoint]


@dataclass
class GridWorld:
    """Simple 3D grid with obstacles, start, and goal positions."""

    settings: GridSettings = field(default_factory=lambda: DEFAULT_GRID)
    rewards: LearningSettings = field(default_factory=lambda: DEFAULT_LEARNING)
    obstacles: Optional[Set[GridPoint]] = None
    rng: random.Random = field(default_factory=random.Random)

    def __post_init__(self) -> None:
        if self.obstacles is None:
            self.obstacles = self._generate_obstacles()
        self._current_state: GridPoint = self.settings.start

    def reset(self) -> GridPoint:
        """Reset the environment to the start state."""
        self.obstacles = self._generate_obstacles()
        self._current_state = self.settings.start
        return self._current_state

    def step(self, action: Action) -> Tuple[GridPoint, float, bool]:
        """Apply an action, returning (next_state, reward, done)."""
        if action not in ACTION_VECTORS:
            raise ValueError(f"Invalid action: {action}")

        # Stochastic action: sometimes actions fail or drift
        actual_action = action
        if self.rng.random() < self.rewards.action_failure_rate:
            # Action fails: either no movement or random drift
            if self.rng.random() < 0.5:
                # No movement (action completely fails)
                return self._current_state, self.rewards.reward_step * 2, False  # Extra penalty
            else:
                # Random drift to adjacent action
                available_actions = list(ACTION_VECTORS.keys())
                actual_action = self.rng.choice(available_actions)

        proposed = self._apply_action(self._current_state, ACTION_VECTORS[actual_action])
        reward = 0.0
        done = False

        if proposed == self.settings.goal:
            reward = self.rewards.reward_goal
            done = True
            self._current_state = proposed
        elif not self._is_within_bounds(proposed) or proposed in self.obstacles:
            reward = self.rewards.reward_obstacle
        else:
            reward = self.rewards.reward_step
            self._current_state = proposed

        return self._current_state, reward, done

    def get_actions(self) -> Sequence[Action]:
        return tuple(ACTION_VECTORS.keys())

    def get_state(self) -> GridPoint:
        return self._current_state

    def iter_states(self) -> Iterable[GridPoint]:
        for layer in range(self.settings.layers):
            for row in range(self.settings.rows):
                for col in range(self.settings.cols):
                    yield (row, col, layer)

    def make_snapshot(self) -> GridSnapshot:
        return GridSnapshot(
            rows=self.settings.rows,
            cols=self.settings.cols,
            layers=self.settings.layers,
            start=self.settings.start,
            goal=self.settings.goal,
            obstacles=frozenset(self.obstacles or set()),
        )

    def clone(self) -> "GridWorld":
        return GridWorld(
            settings=self.settings,
            rewards=self.rewards,
            obstacles=set(self.obstacles) if self.obstacles else None,
            rng=random.Random(self.rng.random()),
        )

    def _generate_obstacles(self) -> Set[GridPoint]:
        obstacles: Set[GridPoint] = set()
        attempt = 0
        while True:
            attempt += 1
            obstacles.clear()
            import time
            self.rng.seed(int(time.time() * 1000) + attempt)
            while len(obstacles) < self.settings.obstacle_count:
                point = (
                    self.rng.randrange(self.settings.rows),
                    self.rng.randrange(self.settings.cols),
                    self.rng.randrange(self.settings.layers),
                )
                if point in (self.settings.start, self.settings.goal):
                    continue
                obstacles.add(point)
            if self._has_path(obstacles):
                return set(obstacles)

    def _has_path(self, obstacles: Set[GridPoint]) -> bool:
        """Breadth-first search to ensure the goal is reachable."""
        frontier: Deque[GridPoint] = deque([self.settings.start])
        visited: Set[GridPoint] = {self.settings.start}
        while frontier:
            row, col, layer = frontier.popleft()
            if (row, col, layer) == self.settings.goal:
                return True
            for dr, dc, dl in ACTION_VECTORS.values():
                nxt = (row + dr, col + dc, layer + dl)
                if nxt in visited:
                    continue
                if not self._is_within_bounds(nxt):
                    continue
                if nxt in obstacles:
                    continue
                frontier.append(nxt)
                visited.add(nxt)
        return False

    def _is_within_bounds(self, point: GridPoint) -> bool:
        row, col, layer = point
        return (
            0 <= row < self.settings.rows
            and 0 <= col < self.settings.cols
            and 0 <= layer < self.settings.layers
        )

    @staticmethod
    def _apply_action(point: GridPoint, delta: Tuple[int, int, int]) -> GridPoint:
        return point[0] + delta[0], point[1] + delta[1], point[2] + delta[2]

    def get_obstacle_distances(self, position: GridPoint) -> Tuple[int, ...]:
        """Get distance to nearest obstacle in each direction (N, S, W, E)."""
        distances = []
        for action_vector in ACTION_VECTORS.values():
            distance = 0
            current = position
            while True:
                distance += 1
                next_pos = self._apply_action(current, action_vector)
                if not self._is_within_bounds(next_pos) or next_pos in self.obstacles:
                    break
                current = next_pos
            distances.append(distance)
        return tuple(distances)

    def get_goal_direction(self, position: GridPoint) -> Tuple[int, int, int]:
        """Get relative vector from current position to goal (2D only)."""
        return (
            self.settings.goal[0] - position[0],
            self.settings.goal[1] - position[1],
            0  # No Z-axis in 2D
        )



def create_default_world() -> GridWorld:
    """Factory that mirrors the defaults used across the project."""
    base_world = GridWorld(settings=DEFAULT_GRID, rewards=DEFAULT_LEARNING)
    base_world.reset()
    return base_world

def clone_world(world: GridWorld) -> GridWorld:
    """Create a lightweight copy with identical configuration and layout."""
    return GridWorld(
        settings=world.settings,
        rewards=world.rewards,
        obstacles=set(world.obstacles) if world.obstacles else None,
    )
