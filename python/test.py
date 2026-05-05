import argparse
from pathlib import Path

from stable_baselines3 import PPO

from curriculum import CURRICULUM_STAGES, get_stage
from env import PokemonFireRedEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a trained Pokemon FireRed PPO policy.")
    parser.add_argument("--stage", default="bedroom_center", help="Curriculum stage name to evaluate.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a saved PPO model without or with the .zip suffix. Defaults to models/ppo_firered_<stage>.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override episode length for the stage.")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy actions.")
    parser.add_argument("--list-stages", action="store_true", help="Print available curriculum stages and exit.")
    return parser.parse_args()


def list_stages() -> None:
    for stage in CURRICULUM_STAGES:
        print(
            f"{stage.name}: target=({stage.target_x}, {stage.target_y}, map {stage.target_map}), "
            f"max_steps={stage.max_steps} | {stage.description}"
        )


def main():
    args = parse_args()
    if args.list_stages:
        list_stages()
        return

    stage = get_stage(args.stage)
    env = PokemonFireRedEnv(stage_name=stage.name, max_steps=args.max_steps, debug=True)

    model_path = args.model_path
    if model_path is None:
        model_path = Path("models") / f"ppo_firered_{stage.name}"

    model = PPO.load(str(model_path))

    obs, info = env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=args.deterministic)
        obs, reward, terminated, truncated, info = env.step(action)

        print(
            f"stage={info['stage']}, "
            f"action={info['actionName']}, "
            f"x={info['state']['x']}, "
            f"y={info['state']['y']}, "
            f"map={info['state']['mapId']}, "
            f"distance={info['distance']}, "
            f"progress={info['progressRatio']:.2f}, "
            f"reward={reward:.3f}, "
            f"success={info['success']}"
        )

        done = terminated or truncated


if __name__ == "__main__":
    main()
