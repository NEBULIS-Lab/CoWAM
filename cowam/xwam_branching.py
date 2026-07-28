"""Deterministic X-WAM proposal caching and static-geometry evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .baselines import StaticCollisionResult
from .proposers.xwam import (
    XWAMObservation,
    array_sha256,
    extract_xwam_observation,
    official_xwam_seed,
    relative_actions_to_absolute_ee,
)
from .xwam_runtime import (
    XWAMCandidatePool,
    XWAMRPCClient,
    load_candidate_pool,
    save_candidate_pool,
)

XWAM_PROPOSAL_CACHE_VERSION = "0.1.0"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def xwam_generation_seeds(
    *,
    task_index: int,
    episode_seed: int,
    replan_index: int,
    count: int,
) -> tuple[int, ...]:
    if min(task_index, episode_seed, replan_index) < 0 or count <= 0:
        raise ValueError("X-WAM seed coordinates must be non-negative and count positive")
    seeds = tuple(
        official_xwam_seed(task_index, episode_seed, replan_index * count + offset)
        for offset in range(count)
    )
    if len(set(seeds)) != count:
        raise RuntimeError("X-WAM deterministic seed derivation produced a collision")
    return seeds


def xwam_pool_digest(pool: XWAMCandidatePool) -> str:
    rows = [
        {
            "candidate_id": source.execution_candidate.candidate_id,
            "generation_seed": sample.generation_seed,
            "relative_action_sha256": source.relative_action_sha256,
            "absolute_ee_sha256": source.absolute_ee_sha256,
            **sample.digests(),
        }
        for source, sample in zip(pool.sources, pool.samples, strict=True)
    ]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def xwam_hold_action(observation: XWAMObservation) -> tuple[float, ...]:
    action = relative_actions_to_absolute_ee(
        observation.proprio,
        np.zeros((1, 14), dtype=np.float32),
    )[0]
    return tuple(float(value) for value in action)


@dataclass(frozen=True, slots=True)
class XWAMProposalResult:
    observation: XWAMObservation
    pool: XWAMCandidatePool
    generation_seeds: tuple[int, ...]
    pool_digest: str
    cache_key: str
    cache_dir: Path
    cache_hit: bool
    generation_seconds: float

    def manifest(self) -> dict[str, Any]:
        return {
            "schema_version": XWAM_PROPOSAL_CACHE_VERSION,
            "candidate_count": len(self.pool.candidates),
            "candidate_ids": [
                candidate.candidate_id for candidate in self.pool.candidates
            ],
            "generation_seeds": list(self.generation_seeds),
            "pool_digest_sha256": self.pool_digest,
            "catalog_digest_sha256": self.pool_digest,
            "candidate_digest_sha256": self.pool_digest,
            "cache_key": self.cache_key,
            "cache_dir": str(self.cache_dir),
            "cache_hit": self.cache_hit,
            "generation_seconds": self.generation_seconds,
            "candidate_origin": "natural_xwam",
            "event_support_added": False,
            "selected_origin_counts": {"natural_xwam": len(self.pool.candidates)},
        }


class XWAMProposalProvider:
    """Generate or integrity-load one model-versioned paired X-WAM pool."""

    def __init__(
        self,
        client: XWAMRPCClient,
        *,
        cache_root: Path,
        cache_namespace: str,
    ) -> None:
        if not cache_namespace.strip():
            raise ValueError("X-WAM cache namespace must not be empty")
        self.client = client
        self.cache_root = cache_root.expanduser().resolve()
        self.cache_namespace = cache_namespace

    def _cache_key(
        self,
        observation: XWAMObservation,
        seeds: tuple[int, ...],
    ) -> str:
        payload = {
            "schema_version": XWAM_PROPOSAL_CACHE_VERSION,
            "namespace": self.cache_namespace,
            "video_sha256": array_sha256(observation.video),
            "proprio_sha256": array_sha256(observation.proprio),
            "prompt_sha256": hashlib.sha256(observation.prompt.encode("utf-8")).hexdigest(),
            "seeds": list(seeds),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def propose(
        self,
        raw_observation: dict[str, Any],
        *,
        prompt: str,
        task_index: int,
        episode_seed: int,
        replan_index: int,
        count: int,
    ) -> XWAMProposalResult:
        observation = extract_xwam_observation(raw_observation, prompt)
        seeds = xwam_generation_seeds(
            task_index=task_index,
            episode_seed=episode_seed,
            replan_index=replan_index,
            count=count,
        )
        cache_key = self._cache_key(observation, seeds)
        cache_dir = self.cache_root / self.cache_namespace / cache_key
        complete = cache_dir / "CACHE_COMPLETE"
        started = time.perf_counter()
        if complete.is_file():
            pool = load_candidate_pool(cache_dir, observation)
            cache_hit = True
            generation_seconds = 0.0
        else:
            if cache_dir.exists() and any(cache_dir.iterdir()):
                raise RuntimeError(f"Incomplete X-WAM cache entry requires audit: {cache_dir}")
            pool = self.client.generate(observation, seeds=seeds)
            if len(pool.candidates) != count:
                raise RuntimeError("X-WAM server returned the wrong candidate count")
            generation_seconds = time.perf_counter() - started
            persisted = save_candidate_pool(cache_dir, pool)
            request_manifest = {
                "schema_version": XWAM_PROPOSAL_CACHE_VERSION,
                "namespace": self.cache_namespace,
                "cache_key": cache_key,
                "endpoint": self.client.endpoint,
                "generation_seeds": list(seeds),
                "video_sha256": array_sha256(observation.video),
                "proprio_sha256": array_sha256(observation.proprio),
                "prompt_sha256": hashlib.sha256(
                    observation.prompt.encode("utf-8")
                ).hexdigest(),
                "generation_seconds": generation_seconds,
                "paired_manifest": persisted["manifest_path"],
            }
            _write_json(cache_dir / "request_manifest.json", request_manifest)
            complete.touch()
            cache_hit = False
        return XWAMProposalResult(
            observation=observation,
            pool=pool,
            generation_seeds=seeds,
            pool_digest=xwam_pool_digest(pool),
            cache_key=cache_key,
            cache_dir=cache_dir,
            cache_hit=cache_hit,
            generation_seconds=generation_seconds,
        )


@dataclass(frozen=True, slots=True)
class XWAMStaticGeometryEvaluation:
    conversions: tuple[Any, ...]
    collision_results: tuple[StaticCollisionResult, ...]


def evaluate_xwam_static_geometry(
    pool: XWAMCandidatePool,
    *,
    converter: Any,
    collision_checker: Any,
    current_qpos: np.ndarray,
) -> XWAMStaticGeometryEvaluation:
    collision_checker.set_current_state(np.asarray(current_qpos, dtype=np.float64))
    conversions = tuple(converter.convert(source) for source in pool.sources)
    results = []
    for conversion in conversions:
        if not conversion.valid:
            results.append(
                StaticCollisionResult(
                    candidate_id=conversion.candidate_id,
                    collision_free=False,
                    first_collision_step=None,
                    minimum_interarm_distance=None,
                    collision_pairs=(),
                    checked_steps=0,
                    geometry_mode="xwam_clik_conversion_rejected",
                )
            )
            continue
        candidate = conversion.qpos_candidate
        results.append(
            collision_checker.evaluate(
                candidate.candidate_id,
                np.asarray(candidate.actions, dtype=np.float64),
            )
        )
    return XWAMStaticGeometryEvaluation(conversions, tuple(results))
