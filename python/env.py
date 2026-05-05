from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from curriculum import CURRICULUM_STAGES, get_stage


class PokemonFireRedEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        bridgeDir: str | None = None,
        stage_name: str = "bedroom_center",
        max_steps: int | None = None,
        state_timeout: float = 10.0,
        debug: bool = False,
    ):
        super().__init__()

        baseDir = Path(__file__).resolve().parent
        self.bridgeDir = (
            (baseDir.parent / "BizHawk-2.11-win-x64").resolve()
            if bridgeDir is None
            else Path(bridgeDir).resolve()
        )

        self.actionPath = self.bridgeDir / "action.json"
        self.statePath = self.bridgeDir / "state.json"
        self.resetPath = self.bridgeDir / "reset.flag"

        self.debug = debug
        self.stage = get_stage(stage_name)
        self.maxSteps = max_steps if max_steps is not None else self.stage.max_steps
        self.stateTimeout = state_timeout

        self.actions = ["UP", "DOWN", "LEFT", "RIGHT"]
        self.action_space = spaces.Discrete(len(self.actions))

        # x, y, mapId, dx, dy, distance, progress_ratio, stage_index
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, -100, -100, 0, 0, 0], dtype=np.float32),
            high=np.array([100, 100, 255, 100, 100, 200, 1, len(CURRICULUM_STAGES)], dtype=np.float32),
            dtype=np.float32,
        )

        self.stepCount = 0
        self.actionCounter = 0
        self.lastObservedFrame = -1
        self.lastStateText = ""
        self.lastPos: tuple[int, int, int] | None = None
        self.lastDistance: int | None = None
        self.bestDistance: int | None = None
        self.spawnState: dict[str, Any] | None = None
        self.hasReachedTargetMap = False
        self.visitCounts: dict[tuple[int, int, int], int] = {}

        print("Bridge directory:", self.bridgeDir)
        print("Action path:", self.actionPath)
        print("State path:", self.statePath)
        print("Reset path:", self.resetPath)
        print("Curriculum stage:", self.stage.name)
        print("State timeout:", self.stateTimeout)

    def _stage_index(self) -> int:
        for index, stage in enumerate(CURRICULUM_STAGES):
            if stage.name == self.stage.name:
                return index
        raise RuntimeError(f"Stage '{self.stage.name}' is missing from CURRICULUM_STAGES")

    def _write_action(self, actionName: str) -> int:
        self.actionCounter += 1
        payload = {"action": actionName, "action_id": self.actionCounter}
        self.actionPath.write_text(json.dumps(payload))
        return self.actionCounter

    def _read_state(
        self,
        timeout: float | None = None,
        min_frame: int | None = None,
        expected_action_id: int | None = None,
    ) -> dict[str, Any]:
        if timeout is None:
            timeout = self.stateTimeout

        start = time.time()

        while time.time() - start < timeout:
            if self.statePath.exists():
                try:
                    text = self.statePath.read_text().strip()
                    if not text or text == self.lastStateText:
                        time.sleep(0.01)
                        continue

                    state = json.loads(text)
                    if not all(key in state for key in ("x", "y", "mapId")):
                        time.sleep(0.01)
                        continue

                    frame = int(state.get("frame", -1))
                    action_id = int(state.get("action_id", -1))

                    if min_frame is not None and frame < min_frame:
                        time.sleep(0.01)
                        continue

                    if expected_action_id is not None and action_id != expected_action_id:
                        time.sleep(0.01)
                        continue

                    self.lastStateText = text
                    self.lastObservedFrame = frame
                    return state
                except json.JSONDecodeError:
                    pass

            time.sleep(0.01)

        raise TimeoutError("Timed out waiting for BizHawk state.json update")

    def _distance(self, state: dict[str, Any]) -> int:
        return abs(state["x"] - self.stage.target_x) + abs(state["y"] - self.stage.target_y)

    def _progress_ratio(self, state: dict[str, Any]) -> float:
        if self.spawnState is None:
            return 0.0

        initial_distance = max(1, self._distance(self.spawnState))
        distance = self._distance(state)
        return float(np.clip(1.0 - (distance / initial_distance), 0.0, 1.0))

    def _obs_from_state(self, state: dict[str, Any]) -> np.ndarray:
        dx = self.stage.target_x - state["x"]
        dy = self.stage.target_y - state["y"]
        distance = self._distance(state)

        return np.array(
            [
                state["x"],
                state["y"],
                state["mapId"],
                dx,
                dy,
                distance,
                self._progress_ratio(state),
                self._stage_index(),
            ],
            dtype=np.float32,
        )

    def _progress_reward_scale(self, state: dict[str, Any]) -> float:
        if state["mapId"] == self.stage.target_map:
            return 1.0
        return self.stage.off_map_progress_scale

    def _revisit_penalty(self, pos: tuple[int, int, int]) -> float:
        visits = self.visitCounts.get(pos, 0)
        if visits <= 0:
            return 0.0
        return self.stage.revisit_penalty * visits

    def _reward_from_state(self, state: dict[str, Any]) -> float:
        pos = (state["x"], state["y"], state["mapId"])
        reward = self.stage.step_penalty
        progress_scale = self._progress_reward_scale(state)
        reward += self._revisit_penalty(pos)

        if state["mapId"] == self.stage.target_map and not self.hasReachedTargetMap:
            self.hasReachedTargetMap = True
            reward += 1.0

        if state["mapId"] != self.stage.target_map:
            if self.stage.terminate_on_wrong_map or self.hasReachedTargetMap:
                reward += self.stage.off_map_penalty

            if self.lastPos is not None and pos != self.lastPos:
                reward += self.stage.move_reward * progress_scale
            elif self.lastPos is not None and pos == self.lastPos:
                reward += self.stage.stall_penalty

            self.lastPos = pos
            self.lastDistance = None
            self.visitCounts[pos] = self.visitCounts.get(pos, 0) + 1
            return reward

        currentDistance = self._distance(state)

        if self.lastDistance is not None:
            delta = self.lastDistance - currentDistance
            if delta > 0:
                reward += self.stage.progress_reward * delta * progress_scale
            elif delta < 0:
                reward += self.stage.regress_penalty * abs(delta)

        if self.bestDistance is None or currentDistance < self.bestDistance:
            self.bestDistance = currentDistance
            reward += 0.25 * progress_scale

        if self.lastPos is not None and pos != self.lastPos:
            reward += self.stage.move_reward * progress_scale
        elif self.lastPos is not None and pos == self.lastPos:
            reward += self.stage.stall_penalty

        if self._is_done(state):
            reward += self.stage.goal_reward

        self.lastPos = pos
        self.lastDistance = currentDistance
        self.visitCounts[pos] = self.visitCounts.get(pos, 0) + 1
        return reward

    def _reached_goal(self, state: dict[str, Any]) -> bool:
        if state["mapId"] != self.stage.target_map:
            return False

        if not self.stage.require_exact_position:
            return True

        return state["x"] == self.stage.target_x and state["y"] == self.stage.target_y

    def _is_done(self, state: dict[str, Any]) -> bool:
        if self._reached_goal(state):
            return True

        return self.stage.terminate_on_wrong_map and state["mapId"] != self.stage.target_map

    def _episode_info(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "state": state,
            "stage": self.stage.name,
            "stageDescription": self.stage.description,
            "target": {
                "x": self.stage.target_x,
                "y": self.stage.target_y,
                "mapId": self.stage.target_map,
            },
            "distance": self._distance(state),
            "bestDistance": self.bestDistance,
            "success": self._reached_goal(state),
            "progressRatio": self._progress_ratio(state),
        }

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)

        self.stepCount = 0
        self.lastPos = None
        self.lastDistance = None
        self.bestDistance = None
        self.lastStateText = ""
        self.lastObservedFrame = -1
        self.hasReachedTargetMap = False
        self.visitCounts = {}

        self.resetPath.write_text("reset")
        time.sleep(0.3)

        action_id = self._write_action("UP")
        state = self._read_state(expected_action_id=action_id)
        self.spawnState = state
        spawn_pos = (state["x"], state["y"], state["mapId"])
        self.visitCounts[spawn_pos] = 1

        return self._obs_from_state(state), self._episode_info(state)

    def step(self, action: int):
        self.stepCount += 1

        actionName = self.actions[action]
        previous_frame = self.lastObservedFrame
        action_id = self._write_action(actionName)

        state = self._read_state(
            min_frame=(previous_frame + 1) if previous_frame >= 0 else None,
            expected_action_id=action_id,
        )
        obs = self._obs_from_state(state)
        reward = self._reward_from_state(state)
        terminated = self._is_done(state)
        truncated = self.stepCount >= self.maxSteps

        info = self._episode_info(state)
        info["actionName"] = actionName

        if self.debug:
            print(
                f"stage={self.stage.name}, action={actionName}, state={state}, "
                f"distance={info['distance']}, reward={reward:.3f}, success={info['success']}"
            )

        return obs, reward, terminated, truncated, info
