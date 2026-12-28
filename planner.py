"""DRL-VO wrapper for the arena_planners bridge."""

from __future__ import annotations

import os
import pathlib

import numpy as np
from arena_planners.sdk import load_manifest, main_loop

from policy import DrlVoPolicy

_WEIGHTS = os.path.join(os.path.dirname(__file__), "model", "drl_vo")

_RANGE_LIMIT: float = 30.0
_VX_LIMIT: float = 0.5
_WZ_LIMIT: float = 0.7
_SCAN_BEAMS: int = 720
_SCAN_HISTORY_LEN: int = 10
_SUBGOAL_DIST: float = 1.0
_GOAL_TOLERANCE: float = 1.0
_PED_CELL: float = 0.25
_FRONT_ANGLES = np.deg2rad(0.25 * np.arange(-_SCAN_BEAMS // 2, _SCAN_BEAMS // 2))


def _scan_at(canonical: np.ndarray, angles: np.ndarray) -> list[float]:
    """Nearest rays of a heading-first full-circle scan at `angles` from the heading (rad)."""
    rays = np.rint(angles * canonical.size / (2.0 * np.pi)).astype(int) % canonical.size
    return canonical[rays].tolist()


def ped_velocity_map(
    peds: np.ndarray | None, robot_pose: np.ndarray | None
) -> np.ndarray:
    """(2, 80, 80) robot-frame pedestrian velocity map, built as DRL-VO's cnn_data_pub.ped_callback."""
    m = np.zeros((2, 80, 80), dtype=np.float32)
    if peds is None or len(peds) == 0 or robot_pose is None or len(robot_pose) < 3:
        return m
    rx, ry, th = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
    c_, s_ = np.cos(-th), np.sin(-th)
    for _, px, py, vx, vy in np.asarray(peds, dtype=np.float64)[:, :5]:
        dx, dy = px - rx, py - ry
        x, y = c_ * dx - s_ * dy, s_ * dx + c_ * dy
        if 0.0 <= x <= 20.0 and abs(y) <= 10.0:
            r = min(int(np.floor(x / _PED_CELL)), 79)
            c = min(int(np.floor(-(y - 10.0) / _PED_CELL)), 79)
            m[0, r, c] = c_ * vx - s_ * vy
            m[1, r, c] = s_ * vx + c_ * vy
    return m


_policy: DrlVoPolicy | None = None


def _get_policy() -> DrlVoPolicy:
    global _policy
    if _policy is None:
        _policy = DrlVoPolicy(
            weights_path=_WEIGHTS,
            range_limit=_RANGE_LIMIT,
            vx_limit=_VX_LIMIT,
            wz_limit=_WZ_LIMIT,
        )
    return _policy


_scan_history_buffer: list[list[float]] = []
_goal: tuple[float, float] | None = None


def _goal_reached(robot_pose, goal_pose, plan) -> bool:
    """True within the authors' goal-checker tolerance of the episode's goal, of the plan end without one."""
    if robot_pose is None or len(robot_pose) < 2:
        return False
    final = _goal
    if final is None:
        final = goal_pose if plan is None or len(plan) == 0 else plan[-1]
    if final is None or len(final) < 2:
        return False
    return float(np.hypot(final[0] - robot_pose[0], final[1] - robot_pose[1])) <= _GOAL_TOLERANCE


def step(features: dict) -> list[float]:
    """Compute [v, omega] from raw obs (robot_pose, goal_pose, laser_scan, pedestrians)."""
    policy = _get_policy()

    scan_raw = features.get("laser_scan")
    if scan_raw is not None and len(scan_raw) > 0:
        current_scan = _scan_at(np.asarray(scan_raw, dtype=np.float32), _FRONT_ANGLES)
    else:
        current_scan = [_RANGE_LIMIT] * _SCAN_BEAMS

    _scan_history_buffer.append(current_scan)
    if len(_scan_history_buffer) > _SCAN_HISTORY_LEN:
        del _scan_history_buffer[0]
    while len(_scan_history_buffer) < _SCAN_HISTORY_LEN:
        _scan_history_buffer.insert(0, current_scan)
    scan_history = [v for frame in _scan_history_buffer for v in frame]

    robot_pose = features.get("robot_pose")
    goal_pose = features.get("goal_pose")

    sub_goal_rf: tuple[float, float] | None = None
    if robot_pose is not None and goal_pose is not None and len(robot_pose) >= 3 and len(goal_pose) >= 2:
        dx = float(goal_pose[0] - robot_pose[0])
        dy = float(goal_pose[1] - robot_pose[1])
        theta = float(robot_pose[2])
        angle = (np.arctan2(dy, dx) - theta + np.pi) % (2 * np.pi) - np.pi
        sub_goal_rf = (
            float(np.cos(angle) * _SUBGOAL_DIST),
            float(np.sin(angle) * _SUBGOAL_DIST),
        )

    sub_goal = [sub_goal_rf[0], sub_goal_rf[1]] if sub_goal_rf is not None else [0.0, 0.0]

    if _goal_reached(robot_pose, goal_pose, features.get("global_plan")):
        return [0.0, 0.0]

    vx, wz = policy.compute_velocity_commands(
        scan_history=scan_history,
        current_scan=current_scan,
        sub_goal=sub_goal,
        ped_map=ped_velocity_map(features.get("pedestrians"), robot_pose),
    )
    return [vx, wz]


def on_reset(episode_id: str, initial_state: dict | None) -> None:
    global _goal
    goal = None if initial_state is None else initial_state["goal_pose"]
    _goal = None if goal is None else (float(goal["x"]), float(goal["y"]))
    _scan_history_buffer.clear()


if __name__ == "__main__":
    manifest = load_manifest(pathlib.Path(__file__).parent / "planner.yaml")
    main_loop(step, manifest=manifest, on_reset=on_reset)
