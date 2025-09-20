"""Tkinter based GUI for visualising the drone training process."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List, Tuple

from .config import DEFAULT_SIMULATION
from .simulation import SimulationController
from .trainer import DroneTrainer

CELL_SIZE = 48
DRONE_TAG = "drone"
PATH_TAG = "path"


class DroneLearningApp(tk.Tk):
    """Simple Tkinter application wrapping the simulation controller."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Drone Q-Learning Simulator")
        self.resizable(False, False)
        self.trainer = DroneTrainer()
        self.controller = SimulationController(self.trainer, settings=DEFAULT_SIMULATION)
        self.snapshot = self.trainer.base_world.make_snapshot()
        self.stats_var = tk.StringVar()
        self.speed_var = tk.IntVar(value=1)
        self.drone_count_var = tk.IntVar(value=1)
        self._build_ui()
        self._draw_static_elements()
        self._refresh_stats()
        delay = self.controller.settings.playback_delay_ms
        self.after(delay, self._update_loop)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.grid(row=0, column=0, sticky="nsew")

        canvas_width = self.snapshot.cols * CELL_SIZE
        canvas_height = self.snapshot.rows * CELL_SIZE
        self.canvas = tk.Canvas(
            outer,
            width=canvas_width,
            height=canvas_height,
            bg="white",
            highlightthickness=1,
            highlightbackground="#b0b0b0",
        )
        self.canvas.grid(row=0, column=0, rowspan=3, padx=(0, 12))

        controls = ttk.LabelFrame(outer, text="Controls", padding=8)
        controls.grid(row=0, column=1, sticky="new")

        play_button = ttk.Button(controls, text="Play/Pause", command=self.controller.toggle)
        play_button.grid(row=0, column=0, sticky="ew", pady=2)

        step_button = ttk.Button(controls, text="Step Once", command=self._step_once)
        step_button.grid(row=1, column=0, sticky="ew", pady=2)

        reset_button = ttk.Button(controls, text="Reset", command=self._reset)
        reset_button.grid(row=2, column=0, sticky="ew", pady=2)

        speed_frame = ttk.LabelFrame(outer, text="Speed (steps/tick)", padding=8)
        speed_frame.grid(row=1, column=1, sticky="new", pady=(12, 0))
        speed_scale = ttk.Scale(
            speed_frame,
            from_=1,
            to=60,
            orient="horizontal",
            command=self._on_speed_change,
        )
        speed_scale.set(5)
        speed_scale.grid(row=0, column=0, sticky="ew")

        drone_frame = ttk.LabelFrame(outer, text="Parallel drones", padding=8)
        drone_frame.grid(row=2, column=1, sticky="new", pady=(12, 0))
        drone_spin = tk.Spinbox(
            drone_frame,
            from_=1,
            to=self.controller.settings.max_parallel_drones,
            textvariable=self.drone_count_var,
            command=self._on_drone_count_change,
            width=5,
        )
        drone_spin.grid(row=0, column=0, sticky="ew")
        self.drone_count_var.trace_add("write", lambda *_: self._on_drone_count_change())

        stats_frame = ttk.LabelFrame(outer, text="Stats", padding=8)
        stats_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        stats_label = ttk.Label(stats_frame, textvariable=self.stats_var, justify="left")
        stats_label.grid(row=0, column=0, sticky="w")

    def _draw_static_elements(self) -> None:
        # Grid lines
        for row in range(self.snapshot.rows + 1):
            y = row * CELL_SIZE
            self.canvas.create_line(0, y, self.snapshot.cols * CELL_SIZE, y, fill="#d0d0d0")
        for col in range(self.snapshot.cols + 1):
            x = col * CELL_SIZE
            self.canvas.create_line(x, 0, x, self.snapshot.rows * CELL_SIZE, fill="#d0d0d0")

        # Start and goal
        self._fill_cell(self.snapshot.start, color="#c8f7c5")
        self._fill_cell(self.snapshot.goal, color="#c5d8f7")

        # Obstacles
        for obstacle in self.snapshot.obstacles:
            self._fill_cell(obstacle, color="#8d8d8d")

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _on_speed_change(self, value: str) -> None:
        try:
            speed = float(value)
        except ValueError:
            return
        self.controller.set_speed(speed)

    def _on_drone_count_change(self) -> None:
        count = max(1, int(self.drone_count_var.get()))
        self.controller.set_parallel_drones(count)
        self._refresh_canvas()
        self._refresh_stats()

    def _step_once(self) -> None:
        self.controller.step_once()
        self._refresh_canvas()
        self._refresh_stats()

    def _reset(self) -> None:
        self.controller.reset()
        self._refresh_canvas()
        self._refresh_stats()

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _refresh_canvas(self) -> None:
        self.canvas.delete(DRONE_TAG)
        self.canvas.delete(PATH_TAG)
        drone_state = self.trainer.current_primary_state()
        self._draw_path(self.trainer.greedy_path())
        self._fill_cell(drone_state, outline="black", color="#f7c5c5", tag=DRONE_TAG)

    def _draw_path(self, path: List[Tuple[int, int]]) -> None:
        if not path:
            return
        for cell in path:
            self._fill_cell(cell, outline="#ffa500", color="", tag=PATH_TAG)

    def _fill_cell(
        self,
        cell: Tuple[int, int],
        color: str = "",
        outline: str = "",
        tag: str | None = None,
    ) -> None:
        row, col = cell
        x0 = col * CELL_SIZE + 2
        y0 = row * CELL_SIZE + 2
        x1 = x0 + CELL_SIZE - 4
        y1 = y0 + CELL_SIZE - 4
        self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline=outline, tags=tag)

    def _refresh_stats(self) -> None:
        epsilons = ", ".join(f"{e:.2f}" for e in self.trainer.exploration_rates())
        rewards = ", ".join(f"{r:.2f}" for r in self.trainer.stats.last_rewards)
        stats = (
            f"Steps: {self.trainer.stats.total_steps}\n"
            f"Episodes: {self.trainer.stats.episodes_completed}\n"
            f"Exploration: {epsilons}\n"
            f"Last rewards: {rewards}"
        )
        self.stats_var.set(stats)

    # ------------------------------------------------------------------
    # Loop
    # ------------------------------------------------------------------
    def _update_loop(self) -> None:
        self.controller.tick()
        self._refresh_canvas()
        self._refresh_stats()
        delay = self.controller.settings.playback_delay_ms
        self.after(delay, self._update_loop)


def launch_gui() -> None:
    app = DroneLearningApp()
    app.mainloop()
