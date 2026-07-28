# Experiment Protocol

## Candidate pools

Generate and persist one candidate pool for each decision point. Every selector
must consume the same ordered candidates. Re-sampling per method confounds
proposal quality with selection quality.

The policy candidate is draw index zero unless the experiment manifest declares
another fixed baseline before evaluation. Oracle labels may evaluate a frozen
pool, but they must not influence candidate generation or action-only diversity
selection.

## Coordination evidence

Candidate validity is defined over the complete joint future. Labels cover:

- novel collision or unsafe inter-arm convergence;
- shared-object synchronization;
- role assignment and handover support;
- object-state consistency and recoverability;
- task progress and terminal success.

Individual arm plausibility is not sufficient evidence of joint validity. For
factorized diagnostics, retain the full component-source map and evaluate the
joint composition explicitly.

## Comparison groups

The repository supports:

- policy top-1;
- random fixed-pool selection;
- static collision filtering;
- current-state and action-only learned verifiers;
- future-consensus scoring;
- future-conditioned CoWAM;
- Oracle selection for proposal-headroom analysis.

Report selection quality only on decision groups where the fixed pool contains
an alternative with a different outcome. Report overall task success
separately so opportunity prevalence remains visible.

## Controlled interventions

Timing delay, role swap, premature release, and collision-convergence
interventions are controlled diagnostics. Their construction must be
deterministic, Oracle-free, and marked as synthetic. They test whether the
verifier detects coordination violations; they do not estimate the prevalence
of those violations in natural proposals.

## Statistics

Use task-seed groups as the resampling unit. Prefer paired bootstrap confidence
intervals and paired tests because selectors share candidate pools and episode
prefixes. Keep development, calibration, and held-out evaluation splits
separate. Do not tune thresholds on held-out outcomes.

## Required artifacts

Each reportable run should include:

- resolved configuration and schema version;
- source revision and dependency snapshot;
- immutable candidate and future records;
- selector decisions and per-candidate scores;
- task-level outcomes and timing;
- a machine-readable summary;
- media manifests when visual evidence is reported.

`cowam.artifacts` and `scripts/analysis/validate_run_artifacts.py` implement
these checks.
