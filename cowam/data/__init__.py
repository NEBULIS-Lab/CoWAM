"""Counterfactual dataset discovery, encoding, and validation."""

from .counterfactual import (
    DATASET_VERSION,
    FUTURE_FEATURE_NAMES,
    BuildResult,
    DecisionBundle,
    build_counterfactual_dataset,
    discover_decision_bundles,
    encode_future_frame,
)

__all__ = [
    "DATASET_VERSION",
    "FUTURE_FEATURE_NAMES",
    "BuildResult",
    "DecisionBundle",
    "build_counterfactual_dataset",
    "discover_decision_bundles",
    "encode_future_frame",
]
