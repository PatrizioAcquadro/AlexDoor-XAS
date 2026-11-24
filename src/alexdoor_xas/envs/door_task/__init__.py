"""Register the single supported Purdue robot runtime."""

import gymnasium as gym

DOOR_PUSH_PURDUE_ENV_ID = "AlexDoor-DoorPush-Purdue-v0"

gym.register(
    id=DOOR_PUSH_PURDUE_ENV_ID,
    entry_point="alexdoor_xas.envs.door_task.door_push_purdue_env:DoorPushPurdueEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": (
            "alexdoor_xas.envs.door_task.door_push_purdue_env_cfg:DoorPushPurdueEnvCfg"
        )
    },
)


def spawn_door_ground(*, native_steel=False):
    """Spawn the floor used by the inspection and robot scenes."""
    from isaaclab.sim import GroundPlaneCfg
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

    ground = GroundPlaneCfg()
    if not native_steel:
        ground.usd_path = f"{ISAAC_NUCLEUS_DIR}/Environments/Grid/default_environment.usd"
        ground.color = (0.0, 0.0, 0.0)
    ground.func("/World/Ground", ground)
