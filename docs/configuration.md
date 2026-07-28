# Configuration

Configuration files under `configs/` are examples for the supported protocols.
Paths to external repositories, checkpoints, datasets, and caches are supplied
at runtime rather than committed.

## System resources

`configs/system/local.example.yaml` uses environment-variable expansion for
all external resources. A local resolved copy is ignored by Git.

## Coordination contracts

Files under `configs/coordination/` define task groups, semantic objects,
coordination events, and thresholds. Changes to these files alter the labeling
contract and should receive a new version.

## Experiments

Files under `configs/experiments/` define candidate counts, horizons, seeds,
calibration rules, and evaluation matrices. They are examples, not downloaded
model manifests. Use command-line paths or a local ignored overlay for
artifacts.

## Validation

JSON and YAML files should remain human-readable and include a schema or
protocol version. Resolve paths before launching a run and store the resolved
configuration with the run artifacts.
