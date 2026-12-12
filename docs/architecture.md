# Architecture

CoWAM is a selector and verification layer for multi-agent manipulation. It
does not require a particular policy or world model. Upstream components
provide a fixed pool of candidate joint actions; CoWAM predicts or consumes a
future for every candidate and chooses an admissible action under a
coordination contract.

## Decision loop

At every replan:

1. A proposer produces an ordered pool of joint action chunks.
2. A future source predicts the joint multi-camera and proprioceptive future
   conditioned on each complete joint action.
3. A coordination verifier scores typed obligations such as inter-arm
   separation, synchronization, role compatibility, shared-object consistency,
   recoverability, and task progress.
4. Calibration converts model scores into decision bounds.
5. The selector preserves the policy candidate, overrides it with a lower-risk
   admissible candidate, or abstains when the pool does not support a safe
   decision.
6. The environment executes a prefix and replans.

Every baseline and ablation consumes the same persisted candidate IDs. This
separates proposal headroom from selector quality.

## Core interfaces

The versioned data contracts live in [`cowam/schemas.py`](../cowam/schemas.py):

- `JointActionCandidate` stores a complete multi-agent action chunk.
- `PredictedFuture` stores action-conditioned future evidence.
- `CoordinationLabels` stores typed validity outcomes.
- `CoordinationScores` stores six risk estimates, expected progress and uncertainty.
- `SelectionResult` records the selected ID, ranking, admissible set and fallback reason.

Component-specific objects must be converted at an integration boundary before
they enter persisted datasets or selector APIs.

## Implementations

Start with the [Lift Pot example](../examples/lift_pot.py) to see how
[`audit_event_contract`](../cowam/event_conditioned_coordination.py) checks a
trajectory. The [robosuite benchmark](../benchmarks/robosuite_coord/) is a
standalone implementation using simulator state and predicted mid-chunk and
end-of-chunk states. The main runtime is organized as follows:

- `cowam/proposers`: FastWAM, X-WAM, timing, diversity, and event-diverse
  candidate adapters.
- `cowam/coordination`: contact, progress, role, synchronization, and expanded
  coordination labeling.
- `cowam/learned`: action/future encoders, learned verifiers, calibration,
  training, and runtime selection.
- `cowam/selectors`: deterministic risk-aware selection.
- `cowam/evaluation`: fixed-pool comparisons, paired statistics, bootstrap
  intervals, opportunity audits, and reproducibility checks.
- `cowam/environments`: RoboTwin state and end-effector action adapters.

RoboTwin and external world models remain in their own environments. CoWAM
communicates with them through arrays, JSON records, and the X-WAM RPC adapter
instead of importing their complete runtime into the lightweight orchestrator.

## Action ownership

CoWAM consumes complete joint candidates. A candidate may be generated jointly
by one model or assembled upstream from agent-specific proposals, but it must
be frozen as one joint action before future prediction and comparison. CoWAM
never changes the candidate pool between selectors.
