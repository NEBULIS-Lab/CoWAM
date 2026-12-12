# RoboTwin Action Contract

## Joint positions

The installed FastWAM RoboTwin adapter consumes and emits absolute joint-position
actions through `TASK_ENV.take_action(action, action_type="qpos")`.

The vector dimension is 14 and ordering is fixed:

| Slice | Meaning |
|---|---|
| `0:6` | left arm joints |
| `6` | left gripper |
| `7:13` | right arm joints |
| `13` | right gripper |

The same 14-D ordering appears in RoboTwin observations under
`joint_action.vector` and in FastWAM's released state/action normalization file.
The executable contract is `cowam.schemas.ROBOTWIN_QPOS_14`.

Before a baseline run, check the following:

1. confirm that each denormalized FastWAM chunk has shape `[T, 14]`;
2. confirm that snapshot restoration reproduces the initial 14-D state and task
   outcome after branching.

## End-effector poses

The [event contract audit](../cowam/event_conditioned_coordination.py)
consumes absolute end-effector poses, not joint positions. Use the
`ROBOTWIN_EE_16` layout in [`cowam/schemas.py`](../cowam/schemas.py).
Each row of a trajectory has shape `[16]`:

| Field | Left | Right |
|---|---|---|
| Position (x, y, z), metres | `0:3` | `8:11` |
| Quaternion (w, x, y, z) | `3:7` | `11:15` |
| Gripper | `7` | `15` |

The [Lift Pot example](../examples/lift_pot.py) compares vertical displacement
relative to each arm's starting height at every step.
