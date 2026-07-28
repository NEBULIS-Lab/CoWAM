"""Nested X-WAM proposal generation with an explicit guidance schedule."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .proposers.xwam import (
    array_sha256,
    extract_xwam_observation,
    official_xwam_seed,
)
from .xwam_branching import xwam_generation_seeds, xwam_pool_digest
from .xwam_runtime import (
    build_candidate_pool,
    load_candidate_pool,
    save_candidate_pool,
)

GUIDED_XWAM_CACHE_VERSION = "cowam-guided-xwam-v0.1"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def validate_cfg_schedule(
    values: list[float] | tuple[float, ...],
    *,
    initial_count: int,
    expanded_count: int,
) -> tuple[float, ...]:
    """Validate a nested schedule whose frozen prefix remains unguided."""
    schedule = tuple(float(value) for value in values)
    if len(schedule) != expanded_count or not 0 < initial_count < expanded_count:
        raise ValueError("CFG schedule must align with the nested candidate pool")
    if not np.isfinite(schedule).all() or min(schedule) < 0.0:
        raise ValueError("CFG values must be finite and non-negative")
    if any(value != 0.0 for value in schedule[:initial_count]):
        raise ValueError("The frozen initial candidate pool must retain CFG=0")
    if not any(value > 0.0 for value in schedule[initial_count:]):
        raise ValueError("Guidance expansion requires a guided extra candidate")
    return schedule


def nested_guided_generation_seeds(
    *,
    task_index: int,
    episode_seed: int,
    replan_index: int,
    initial_count: int,
    expanded_count: int,
    extra_seed_namespace_start: int,
) -> tuple[int, ...]:
    """Preserve exact standard-K seeds and allocate disjoint extra seeds."""
    if not 0 < initial_count < expanded_count:
        raise ValueError("Guided expansion requires a larger candidate pool")
    if extra_seed_namespace_start < 0:
        raise ValueError("The extra seed namespace must be non-negative")
    initial = xwam_generation_seeds(
        task_index=task_index,
        episode_seed=episode_seed,
        replan_index=replan_index,
        count=initial_count,
    )
    extra_count = expanded_count - initial_count
    extras = tuple(
        official_xwam_seed(
            task_index,
            episode_seed,
            extra_seed_namespace_start + replan_index * extra_count + offset,
        )
        for offset in range(extra_count)
    )
    seeds = (*initial, *extras)
    if len(seeds) != len(set(seeds)):
        raise RuntimeError("Nested guided X-WAM seed schedule produced a collision")
    return seeds


def guidance_cache_key(
    *,
    namespace: str,
    observation: Any,
    seeds: tuple[int, ...],
    cfg_schedule: tuple[float, ...],
) -> str:
    payload = {
        "schema_version": GUIDED_XWAM_CACHE_VERSION,
        "namespace": namespace,
        "video_sha256": array_sha256(observation.video),
        "proprio_sha256": array_sha256(observation.proprio),
        "prompt_sha256": hashlib.sha256(
            observation.prompt.encode("utf-8")
        ).hexdigest(),
        "seeds": list(seeds),
        "cfg_schedule": list(cfg_schedule),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class GuidedXWAMProposalResult:
    observation: Any
    pool: Any
    generation_seeds: tuple[int, ...]
    pool_digest: str
    cache_key: str
    cache_dir: Path
    cache_hit: bool
    generation_seconds: float
    cfg_schedule: tuple[float, ...]

    def manifest(self) -> dict[str, Any]:
        cfg_counts = Counter(self.cfg_schedule)
        return {
            "schema_version": GUIDED_XWAM_CACHE_VERSION,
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
            "selected_origin_counts": {
                "unguided_xwam": sum(value == 0.0 for value in self.cfg_schedule),
                "guided_xwam": sum(value > 0.0 for value in self.cfg_schedule),
            },
            "cfg_schedule": list(self.cfg_schedule),
            "cfg_counts": {
                str(value): int(count)
                for value, count in sorted(cfg_counts.items())
            },
            "guidance_diversification": True,
        }


def propose_with_cfg_schedule(
    provider: Any,
    raw_observation: dict[str, Any],
    *,
    prompt: str,
    seeds: tuple[int, ...],
    cfg_schedule: tuple[float, ...],
) -> GuidedXWAMProposalResult:
    """Generate grouped CFG requests and restore requested candidate order."""
    if len(seeds) != len(cfg_schedule) or len(seeds) != len(set(seeds)):
        raise ValueError("Guided X-WAM seeds and CFG schedule must be unique and aligned")
    observation = extract_xwam_observation(raw_observation, prompt)
    cache_key = guidance_cache_key(
        namespace=provider.cache_namespace,
        observation=observation,
        seeds=seeds,
        cfg_schedule=cfg_schedule,
    )
    cache_dir = (
        provider.cache_root
        / provider.cache_namespace
        / GUIDED_XWAM_CACHE_VERSION
        / cache_key
    )
    complete = cache_dir / "CACHE_COMPLETE"
    started = time.perf_counter()
    if complete.is_file():
        pool = load_candidate_pool(cache_dir, observation)
        cache_hit = True
        generation_seconds = 0.0
    else:
        if cache_dir.exists() and any(cache_dir.iterdir()):
            raise RuntimeError(
                f"Incomplete guided X-WAM cache entry requires audit: {cache_dir}"
            )
        grouped_indices: dict[float, list[int]] = {}
        for index, cfg in enumerate(cfg_schedule):
            grouped_indices.setdefault(cfg, []).append(index)
        samples: list[Any | None] = [None] * len(seeds)
        request_rows = []
        for cfg, indices in grouped_indices.items():
            group_seeds = tuple(seeds[index] for index in indices)
            generated = provider.client.generate(
                observation,
                seeds=group_seeds,
                cfg=cfg,
            )
            for index, sample in zip(indices, generated.samples, strict=True):
                samples[index] = sample
            request_rows.append(
                {
                    "cfg": cfg,
                    "indices": indices,
                    "generation_seeds": list(group_seeds),
                }
            )
        if any(sample is None for sample in samples):
            raise RuntimeError("Guided X-WAM omitted one or more candidate samples")
        pool = build_candidate_pool(observation, tuple(samples))
        generation_seconds = time.perf_counter() - started
        persisted = save_candidate_pool(cache_dir, pool)
        _write_json(
            cache_dir / "request_manifest.json",
            {
                "schema_version": GUIDED_XWAM_CACHE_VERSION,
                "namespace": provider.cache_namespace,
                "cache_key": cache_key,
                "endpoint": provider.client.endpoint,
                "generation_seeds": list(seeds),
                "cfg_schedule": list(cfg_schedule),
                "video_sha256": array_sha256(observation.video),
                "proprio_sha256": array_sha256(observation.proprio),
                "prompt_sha256": hashlib.sha256(
                    observation.prompt.encode("utf-8")
                ).hexdigest(),
                "grouped_requests": request_rows,
                "generation_seconds": generation_seconds,
                "paired_manifest": persisted["manifest_path"],
            },
        )
        complete.touch()
        cache_hit = False
    return GuidedXWAMProposalResult(
        observation=observation,
        pool=pool,
        generation_seeds=seeds,
        pool_digest=xwam_pool_digest(pool),
        cache_key=cache_key,
        cache_dir=cache_dir,
        cache_hit=cache_hit,
        generation_seconds=generation_seconds,
        cfg_schedule=cfg_schedule,
    )
