import argparse
import json
from collections import deque
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from curriculum import CURRICULUM_STAGES, get_stage
from env import PokemonFireRedEnv


class SuccessStreakCallback(BaseCallback):
    def __init__(self, success_streak_target: int):
        super().__init__()
        self.success_streak_target = success_streak_target
        self.current_streak = 0
        self.recent_successes: deque[bool] = deque(maxlen=success_streak_target)

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        infos = self.locals.get("infos")

        if dones is None or infos is None:
            return True

        for done, info in zip(dones, infos):
            if not done:
                continue

            success = bool(info.get("success", False))
            self.recent_successes.append(success)

            if success:
                self.current_streak += 1
            else:
                self.current_streak = 0

            if self.current_streak >= self.success_streak_target:
                print(
                    f"Early stopping: reached {self.current_streak} consecutive successful episodes."
                )
                return False

        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on a Pokemon FireRed curriculum stage.")
    parser.add_argument("--stage", default="bedroom_center", help="Curriculum stage name to train.")
    parser.add_argument("--timesteps", type=int, default=100_000, help="Total PPO timesteps.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override episode length for the stage.")
    parser.add_argument(
        "--state-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for BizHawk to produce a new state before raising a timeout.",
    )
    parser.add_argument("--model-dir", default="models", help="Directory where checkpoints are saved.")
    parser.add_argument("--log-dir", default="logs", help="Directory where monitor logs are saved.")
    parser.add_argument("--load-model", default=None, help="Optional saved PPO model to continue training from.")
    parser.add_argument(
        "--auto-load-previous-stage",
        action="store_true",
        help="If set, try to load the previous curriculum stage checkpoint automatically.",
    )
    parser.add_argument(
        "--early-stop-success-streak",
        type=int,
        default=0,
        help="Stop training early after this many consecutive successful episodes. Disabled at 0.",
    )
    parser.add_argument("--debug-env", action="store_true", help="Print step-by-step environment transitions.")
    parser.add_argument("--list-stages", action="store_true", help="Print available curriculum stages and exit.")
    return parser.parse_args()


def list_stages() -> None:
    for stage in CURRICULUM_STAGES:
        print(
            f"{stage.name}: target=({stage.target_x}, {stage.target_y}, map {stage.target_map}), "
            f"max_steps={stage.max_steps} | {stage.description}"
        )


def resolve_previous_stage_checkpoint(stage_name: str, model_dir: Path) -> str | None:
    stage_names = [stage.name for stage in CURRICULUM_STAGES]
    stage_index = stage_names.index(stage_name)
    if stage_index == 0:
        return None

    previous_stage_name = stage_names[stage_index - 1]
    previous_stage_path = model_dir / f"ppo_firered_{previous_stage_name}"
    zip_path = previous_stage_path.with_suffix(".zip")

    if zip_path.exists():
        return str(previous_stage_path)

    return None


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    load_model_path: str | None,
    early_stop_target: int,
) -> None:
    stage = get_stage(args.stage)
    metadata = {
        "stage": stage.to_dict(),
        "timesteps": args.timesteps,
        "max_steps_override": args.max_steps,
        "state_timeout": args.state_timeout,
        "load_model": load_model_path,
        "auto_load_previous_stage": args.auto_load_previous_stage,
        "early_stop_success_streak": early_stop_target,
    }
    path.write_text(json.dumps(metadata, indent=2))


def main():
    args = parse_args()
    if args.list_stages:
        list_stages()
        return

    stage = get_stage(args.stage)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    load_model_path = args.load_model
    if load_model_path is None and args.auto_load_previous_stage:
        load_model_path = resolve_previous_stage_checkpoint(stage.name, model_dir)
        if load_model_path:
            print(f"Auto-loading previous stage checkpoint: {load_model_path}.zip")

    raw_env = PokemonFireRedEnv(
        stage_name=stage.name,
        max_steps=args.max_steps,
        state_timeout=args.state_timeout,
        debug=args.debug_env,
    )
    check_env(raw_env, warn=True)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    monitor_path = log_dir / f"{stage.name}_monitor.csv"
    env = Monitor(raw_env, filename=str(monitor_path))

    if load_model_path:
        model = PPO.load(load_model_path, env=env)
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            verbose=1,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.02,
        )

    callback = None
    if args.early_stop_success_streak > 0:
        callback = SuccessStreakCallback(args.early_stop_success_streak)

    model.learn(total_timesteps=args.timesteps, callback=callback)

    model_path = model_dir / f"ppo_firered_{stage.name}"
    model.save(str(model_path))
    write_metadata(
        model_dir / f"ppo_firered_{stage.name}.json",
        args,
        load_model_path,
        args.early_stop_success_streak,
    )

    print(f"Saved model to {model_path}.zip")
    print(f"Saved monitor log to {monitor_path}")


if __name__ == "__main__":
    main()
