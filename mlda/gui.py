"""Tkinter based GUI for visualising the drone training process (isometric view)."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Dict, Iterable, List, Tuple

from .config import DEFAULT_SIMULATION, GridPoint
from .simulation import SimulationController
from .trainer import DroneTrainer

ISO_TILE_WIDTH = 72
ISO_TILE_HEIGHT = 36
ISO_LAYER_STEP = 24
CANVAS_MARGIN = 120
FLOOR_FILL = "#f0f4f8"
FLOOR_OUTLINE = "#cdd5dd"
OBSTACLE_TOP = "#8d8d8d"
OBSTACLE_LEFT = "#7c7c7c"
OBSTACLE_RIGHT = "#9b9b9b"
PATH_COLOR = "#ffa500"
DRONE_FILL = "#f76e6e"
DRONE_OUTLINE = "#232323"


class DroneLearningApp(tk.Tk):
    """Tk application that presents the 3D grid in an isometric projection."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Drone Q-Learning Simulator")
        self.resizable(False, False)
        self.trainer = DroneTrainer()
        self.controller = SimulationController(self.trainer, settings=DEFAULT_SIMULATION)
        self.snapshot = self.trainer.base_world.make_snapshot()
        self.trainer.train_for_steps(1500)
        self.canvas_width, self.canvas_height, self.origin_x, self.origin_y = self._compute_canvas_metrics()
        self.stats_var = tk.StringVar()
        self.speed_var = tk.IntVar(value=10)
        self.drone_count_var = tk.IntVar(value=1)
        self._build_ui()
        self._refresh_stats()
        self._refresh_canvas()
        delay = self.controller.settings.playback_delay_ms
        self.after(delay, self._update_loop)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.grid(row=0, column=0, sticky="nsew")

        self.canvas = tk.Canvas(
            outer,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="white",
            highlightthickness=1,
            highlightbackground="#b0b0b0",
        )
        self.canvas.grid(row=0, column=0, rowspan=3, padx=(0, 12))

        controls = ttk.LabelFrame(outer, text="Controls", padding=8)
        controls.grid(row=0, column=1, sticky="new")

        play_button = ttk.Button(controls, text="Play/Pause", command=self._toggle)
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
            length=180,
        )
        speed_scale.set(self.speed_var.get())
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

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _toggle(self) -> None:
        self.controller.toggle()

    def _on_speed_change(self, value: str) -> None:
        try:
            speed = float(value)
        except ValueError:
            return
        self.speed_var.set(int(speed))
        self.controller.set_speed(speed)

    def _on_drone_count_change(self) -> None:
        try:
            count = int(self.drone_count_var.get())
        except (tk.TclError, ValueError):
            return
        self.controller.set_parallel_drones(count)
        self._refresh_stats()
        self._refresh_canvas()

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
        self.canvas.delete("all")
        self._draw_floor_tiles()
        self._draw_obstacles()
        self._draw_marker(self.snapshot.start, fill="#c8f7c5", outline="#5f9e5f")
        self._draw_marker(self.snapshot.goal, fill="#c5d8f7", outline="#5f6e9e")
        self._draw_path(self.trainer.greedy_path())
        self._draw_drone(self.trainer.current_primary_state())

    def _draw_floor_tiles(self) -> None:
        tiles = [(row, col) for row in range(self.snapshot.rows) for col in range(self.snapshot.cols)]
        for row, col in sorted(tiles, key=lambda rc: (rc[0] + rc[1], rc[0])):
            polygon = self._tile_polygon((row, col, 0))
            self.canvas.create_polygon(polygon, fill=FLOOR_FILL, outline=FLOOR_OUTLINE)

    def _draw_obstacles(self) -> None:
        ordered = sorted(
            self.snapshot.obstacles,
            key=lambda p: (p[0] + p[1] + p[2], p[2], p[0]),
        )
        for point in ordered:
            self._draw_obstacle(point)

    def _draw_obstacle(self, cell: GridPoint) -> None:
        top, left_face, right_face = self._cube_polygons(cell)
        self.canvas.create_polygon(right_face, fill=OBSTACLE_RIGHT, outline="#7f7f7f")
        self.canvas.create_polygon(left_face, fill=OBSTACLE_LEFT, outline="#6d6d6d")
        self.canvas.create_polygon(top, fill=OBSTACLE_TOP, outline="#6a6a6a", width=1.5)

    def _draw_marker(self, cell: GridPoint, *, fill: str, outline: str) -> None:
        polygon = self._tile_polygon(cell)
        self.canvas.create_polygon(polygon, fill=fill, outline=outline, width=2)

    def _draw_path(self, path: List[GridPoint]) -> None:
        if len(path) < 2:
            return
        centres = [self._iso_center(cell) for cell in path]
        flattened: List[float] = []
        for x, y in centres:
            flattened.extend([x, y])
        self.canvas.create_line(*flattened, fill=PATH_COLOR, width=3, smooth=True)
        for x, y in centres:
            self.canvas.create_oval(
                x - 4,
                y - 4,
                x + 4,
                y + 4,
                fill="#ffe7ba",
                outline=PATH_COLOR,
            )

    def _draw_drone(self, cell: GridPoint) -> None:
        cx, cy = self._iso_center(cell)
        if cell[2] > 0:
            base_x, base_y = self._iso_center((cell[0], cell[1], 0))
            self.canvas.create_line(base_x, base_y, cx, cy, fill="#f7b5b5", dash=(3, 3))
        self.canvas.create_oval(
            cx - 6,
            cy - 6,
            cx + 6,
            cy + 6,
            fill=DRONE_FILL,
            outline=DRONE_OUTLINE,
            width=1.5,
        )

    # ------------------------------------------------------------------
    # Iso geometry helpers
    # ------------------------------------------------------------------
    def _compute_canvas_metrics(self) -> Tuple[int, int, float, float]:
        horizontal_span = (self.snapshot.cols + self.snapshot.rows) * (ISO_TILE_WIDTH / 2)
        vertical_span = (self.snapshot.cols + self.snapshot.rows) * (ISO_TILE_HEIGHT / 2)
        width = int(horizontal_span + CANVAS_MARGIN)
        height = int(vertical_span + self.snapshot.layers * ISO_LAYER_STEP + CANVAS_MARGIN)
        origin_x = width / 2
        origin_y = (CANVAS_MARGIN / 2) + self.snapshot.layers * ISO_LAYER_STEP
        return width, height, origin_x, origin_y

    def _iso_center(self, cell: GridPoint) -> Tuple[float, float]:
        row, col, layer = cell
        x = (col - row) * (ISO_TILE_WIDTH / 2)
        y = (col + row) * (ISO_TILE_HEIGHT / 2) - layer * ISO_LAYER_STEP
        return self.origin_x + x, self.origin_y + y

    def _tile_polygon(self, cell: GridPoint) -> List[float]:
        cx, cy = self._iso_center(cell)
        hw = ISO_TILE_WIDTH / 2
        hh = ISO_TILE_HEIGHT / 2
        return [
            cx,
            cy - hh,
            cx + hw,
            cy,
            cx,
            cy + hh,
            cx - hw,
            cy,
        ]

    def _cube_polygons(self, cell: GridPoint) -> Tuple[List[float], List[float], List[float]]:
        cx, cy = self._iso_center(cell)
        hw = ISO_TILE_WIDTH / 2
        hh = ISO_TILE_HEIGHT / 2
        h = ISO_LAYER_STEP
        top = [
            cx,
            cy - hh,
            cx + hw,
            cy,
            cx,
            cy + hh,
            cx - hw,
            cy,
        ]
        right = [
            cx + hw,
            cy,
            cx + hw,
            cy + h,
            cx,
            cy + hh + h,
            cx,
            cy + hh,
        ]
        left = [
            cx - hw,
            cy,
            cx,
            cy + hh,
            cx,
            cy + hh + h,
            cx - hw,
            cy + h,
        ]
        return top, left, right

    # ------------------------------------------------------------------
    # Stats and loop
    # ------------------------------------------------------------------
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

    def _update_loop(self) -> None:
        self.controller.tick()
        self._refresh_canvas()
        self._refresh_stats()
        delay = self.controller.settings.playback_delay_ms
        self.after(delay, self._update_loop)


def launch_gui() -> None:
    app = DroneLearningApp()
    app.mainloop()
