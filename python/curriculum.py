from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    description: str
    target_x: int
    target_y: int
    target_map: int
    max_steps: int
    require_exact_position: bool = True
    goal_reward: float = 10.0
    step_penalty: float = -0.02
    move_reward: float = 0.08
    stall_penalty: float = -0.05
    revisit_penalty: float = -0.03
    progress_reward: float = 0.6
    regress_penalty: float = -0.3
    off_map_penalty: float = -5.0
    off_map_progress_scale: float = 0.25
    terminate_on_wrong_map: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


CURRICULUM_STAGES: tuple[CurriculumStage, ...] = (
    CurriculumStage(
        name="bedroom_center",
        description="Move from the bedroom spawn toward the center of the room.",
        target_x=8,
        target_y=6,
        target_map=1,
        max_steps=120,
        goal_reward=12.0,
    ),
    CurriculumStage(
        name="bedroom_door_approach",
        description="Move from the bedroom spawn to the tile before exiting the bedroom.",
        target_x=10,
        target_y=2,
        target_map=1,
        max_steps=40,
        goal_reward=14.0,
    ),
    CurriculumStage(
        name="bedroom_exit_transition",
        description="Step through the bedroom door and land on the first stable tile on the upstairs map.",
        target_x=10,
        target_y=2,
        target_map=0,
        max_steps=50,
        require_exact_position=False,
        goal_reward=16.0,
        terminate_on_wrong_map=False,
    ),
    CurriculumStage(
        name="upstairs_landing",
        description="Move away from the bedroom doorway and stabilize on the upstairs landing.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=140,
        goal_reward=16.0,
    ),
    CurriculumStage(
        name="top_of_stairs",
        description="Navigate from the upstairs landing to the top of the staircase.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=160,
        goal_reward=18.0,
    ),
    CurriculumStage(
        name="stairs_transition",
        description="Descend the staircase and land on the first stable downstairs tile.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=180,
        require_exact_position=False,
        goal_reward=20.0,
        terminate_on_wrong_map=False,
    ),
    CurriculumStage(
        name="downstairs_anchor",
        description="Stabilize in the downstairs room after the stair transition.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=180,
        goal_reward=18.0,
    ),
    CurriculumStage(
        name="house_exit_approach",
        description="Navigate downstairs to the tile before the front door.",
        target_x=4,
        target_y=8,
        target_map=0,
        max_steps=120,
        goal_reward=20.0,
        terminate_on_wrong_map=False,
    ),
    CurriculumStage(
        name="house_exit_transition",
        description="Step through the front door and land on the first stable tile outside in Pallet Town.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=220,
        require_exact_position=False,
        goal_reward=24.0,
        terminate_on_wrong_map=False,
    ),
    CurriculumStage(
        name="pallet_spawn_anchor",
        description="Stabilize just outside the house so the agent learns the outdoor spawn area.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=220,
        goal_reward=20.0,
    ),
    CurriculumStage(
        name="pallet_north_path",
        description="Walk from the house exit area toward the north path of Pallet Town.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=260,
        goal_reward=22.0,
    ),
    CurriculumStage(
        name="oak_trigger_approach",
        description="Reach the grass approach area where Professor Oak intercepts the player.",
        target_x=0,
        target_y=0,
        target_map=0,
        max_steps=280,
        goal_reward=26.0,
    ),
)

STAGE_LOOKUP = {stage.name: stage for stage in CURRICULUM_STAGES}


def get_stage(stage_name: str) -> CurriculumStage:
    try:
        return STAGE_LOOKUP[stage_name]
    except KeyError as exc:
        valid = ", ".join(STAGE_LOOKUP)
        raise ValueError(f"Unknown stage '{stage_name}'. Valid stages: {valid}") from exc


def list_stage_names() -> list[str]:
    return [stage.name for stage in CURRICULUM_STAGES]
