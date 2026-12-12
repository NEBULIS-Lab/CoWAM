"""Compare two illustrative lift trajectories with the same start and end poses."""

import numpy as np

from cowam.event_conditioned_coordination import EventContractConfig, audit_event_contract


def main() -> None:
    # Each arm: xyz in metres, quaternion (w, x, y, z), gripper.
    left = [-0.18, 0, 0.3, 1, 0, 0, 0, 0]
    right = [0.18, 0, 0.3, 1, 0, 0, 0, 0]
    synchronized = np.tile(left + right, (9, 1))
    synchronized[:, [2, 10]] += np.linspace(0, 0.2, 9)[:, None]
    delayed = synchronized.copy()
    delayed[:, 10] = np.interp(np.arange(9), [0, 4, 8], [0.3, 0.3, 0.5])

    config = EventContractConfig(maximum_lift_height_delta_m=0.08)
    for name, actions in [("delayed", delayed), ("synchronized", synchronized)]:
        audit = audit_event_contract(
            candidate_id=name,
            task_name="lift_pot",
            absolute_ee_actions=actions,
            initial_object_states={},
            config=config,
        )
        result = "admissible" if audit.admissible else ", ".join(audit.violations)
        print(f"{name}: max lift mismatch {audit.maximum_height_delta_m:.2f} m -> {result}")


if __name__ == "__main__":
    main()
