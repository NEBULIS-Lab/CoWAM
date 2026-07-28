# RoboTwin Action Contract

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

Before a baseline run, the adapter still needs two dynamic checks:

1. confirm that each denormalized FastWAM chunk has shape `[T, 14]`;
2. confirm that snapshot restoration reproduces the initial 14-D state and task
   outcome after branching.
