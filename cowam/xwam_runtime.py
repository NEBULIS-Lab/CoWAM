"""Persistent X-WAM RPC contracts and paired action/RGBD future artifacts."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .proposers.xwam import XWAMObservation, XWAMSourceCandidate, array_sha256

XWAM_RPC_SCHEMA_VERSION = "0.1.0"


def split_tiled_rgbd(
    tiled_video: np.ndarray,
    *,
    view_count: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Split official ``[T,2H,VW,C]`` output into paired RGB/depth views."""
    tiled = np.asarray(tiled_video)
    if tiled.ndim != 4 or tiled.shape[-1] != 3 or tiled.dtype != np.uint8:
        raise ValueError("Tiled X-WAM video must be uint8 with shape [T,2H,VW,3]")
    if tiled.shape[1] % 2 or tiled.shape[2] % view_count:
        raise ValueError("Tiled X-WAM video is not divisible into RGBD view grids")
    height = tiled.shape[1] // 2
    width = tiled.shape[2] // view_count

    def views(modality: np.ndarray) -> np.ndarray:
        reshaped = modality.reshape(
            tiled.shape[0], height, view_count, width, tiled.shape[-1]
        )
        return np.ascontiguousarray(reshaped.transpose(0, 2, 1, 3, 4))

    return views(tiled[:, :height]), views(tiled[:, height:])


@dataclass(frozen=True, slots=True)
class XWAMGeneratedSample:
    generation_seed: int
    relative_actions: np.ndarray
    predicted_proprios: np.ndarray
    rgb_futures: np.ndarray
    depth_futures: np.ndarray

    def __post_init__(self) -> None:
        if self.generation_seed < 0:
            raise ValueError("X-WAM generation seed must be non-negative")
        if self.relative_actions.ndim != 2 or self.relative_actions.shape[1] != 14:
            raise ValueError("X-WAM relative actions must have shape [T,14]")
        if self.relative_actions.dtype != np.float32:
            raise ValueError("X-WAM relative actions must be float32")
        if self.predicted_proprios.ndim != 2 or self.predicted_proprios.shape[1] != 16:
            raise ValueError("X-WAM predicted proprios must have shape [T,16]")
        if self.predicted_proprios.dtype != np.float32:
            raise ValueError("X-WAM predicted proprios must be float32")
        expected_video_prefix = (self.rgb_futures.shape[0], 3)
        if (
            self.rgb_futures.ndim != 5
            or self.rgb_futures.shape[:2] != expected_video_prefix
            or self.rgb_futures.shape[-1] != 3
        ):
            raise ValueError("X-WAM RGB futures must have shape [T,3,H,W,3]")
        if self.depth_futures.shape != self.rgb_futures.shape:
            raise ValueError("X-WAM depth futures must match RGB future shape")
        if self.rgb_futures.dtype != np.uint8 or self.depth_futures.dtype != np.uint8:
            raise ValueError("X-WAM RGB/depth futures must be uint8")
        if not np.isfinite(self.relative_actions).all() or not np.isfinite(
            self.predicted_proprios
        ).all():
            raise ValueError("X-WAM actions/proprios contain non-finite values")

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> XWAMGeneratedSample:
        return cls(
            generation_seed=int(payload["generation_seed"]),
            relative_actions=np.ascontiguousarray(
                payload["relative_actions"], dtype=np.float32
            ),
            predicted_proprios=np.ascontiguousarray(
                payload["predicted_proprios"], dtype=np.float32
            ),
            rgb_futures=np.ascontiguousarray(payload["rgb_futures"], dtype=np.uint8),
            depth_futures=np.ascontiguousarray(
                payload["depth_futures"], dtype=np.uint8
            ),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "generation_seed": self.generation_seed,
            "relative_actions": self.relative_actions,
            "predicted_proprios": self.predicted_proprios,
            "rgb_futures": self.rgb_futures,
            "depth_futures": self.depth_futures,
        }

    def digests(self) -> dict[str, str]:
        return {
            "relative_actions_sha256": array_sha256(self.relative_actions),
            "predicted_proprios_sha256": array_sha256(self.predicted_proprios),
            "rgb_futures_sha256": array_sha256(self.rgb_futures),
            "depth_futures_sha256": array_sha256(self.depth_futures),
        }


@dataclass(frozen=True, slots=True)
class XWAMCandidatePool:
    sources: tuple[XWAMSourceCandidate, ...]
    samples: tuple[XWAMGeneratedSample, ...]

    def __post_init__(self) -> None:
        if not self.sources or len(self.sources) != len(self.samples):
            raise ValueError("X-WAM pool requires one paired sample per source candidate")
        candidate_ids = [source.execution_candidate.candidate_id for source in self.sources]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("X-WAM candidate IDs must be unique")
        for source, sample in zip(self.sources, self.samples, strict=True):
            if source.execution_candidate.generation_seed != sample.generation_seed:
                raise ValueError("X-WAM action and future generation seeds must match")

    @property
    def candidates(self) -> tuple[Any, ...]:
        return tuple(source.execution_candidate for source in self.sources)

    def sample_by_candidate_id(self) -> dict[str, XWAMGeneratedSample]:
        return {
            source.execution_candidate.candidate_id: sample
            for source, sample in zip(self.sources, self.samples, strict=True)
        }


def build_candidate_pool(
    observation: XWAMObservation,
    samples: Sequence[XWAMGeneratedSample],
) -> XWAMCandidatePool:
    sources = []
    for index, sample in enumerate(samples):
        source = XWAMSourceCandidate.from_output(
            sample_index=index,
            generation_seed=sample.generation_seed,
            initial_proprio=observation.proprio,
            relative_actions=sample.relative_actions,
        )
        digests = sample.digests()
        source_candidate = replace(
            source.source_candidate,
            metadata={
                **source.source_candidate.metadata,
                **digests,
                "candidate_origin": "natural_xwam",
            },
        )
        execution_candidate = replace(
            source.execution_candidate,
            metadata={
                **source.execution_candidate.metadata,
                **digests,
                "candidate_origin": "natural_xwam",
            },
        )
        sources.append(
            replace(
                source,
                source_candidate=source_candidate,
                execution_candidate=execution_candidate,
            )
        )
    return XWAMCandidatePool(tuple(sources), tuple(samples))


class XWAMRPCClient:
    """Synchronous local client for a persistent single-GPU X-WAM server."""

    def __init__(
        self,
        endpoint: str,
        *,
        timeout_seconds: float = 3600.0,
        roundtrip: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        if not endpoint:
            raise ValueError("X-WAM endpoint must not be empty")
        if timeout_seconds <= 0.0:
            raise ValueError("X-WAM timeout must be positive")
        self.endpoint = endpoint
        self.timeout_seconds = float(timeout_seconds)
        self._roundtrip_override = roundtrip

    def _roundtrip(self, payload: dict[str, Any]) -> Mapping[str, Any]:
        if self._roundtrip_override is not None:
            return self._roundtrip_override(payload)
        import zmq

        context = zmq.Context.instance()
        socket = context.socket(zmq.REQ)
        timeout_ms = int(round(self.timeout_seconds * 1000.0))
        socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        socket.setsockopt(zmq.LINGER, 0)
        try:
            socket.connect(self.endpoint)
            socket.send(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            return pickle.loads(socket.recv())
        except zmq.Again as error:
            raise TimeoutError(
                f"X-WAM server timed out after {self.timeout_seconds:.1f}s"
            ) from error
        finally:
            socket.close()

    def health(self) -> dict[str, Any]:
        response = dict(
            self._roundtrip(
                {"schema_version": XWAM_RPC_SCHEMA_VERSION, "operation": "health"}
            )
        )
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error", "X-WAM health check failed")))
        return response

    def generate(
        self,
        observation: XWAMObservation,
        *,
        seeds: Sequence[int],
        cfg: float = 0.0,
    ) -> XWAMCandidatePool:
        seeds = tuple(int(seed) for seed in seeds)
        if not seeds or len(seeds) != len(set(seeds)) or min(seeds) < 0:
            raise ValueError("X-WAM seeds must be a non-empty unique non-negative sequence")
        request = {
            "schema_version": XWAM_RPC_SCHEMA_VERSION,
            "operation": "generate",
            "video": observation.video,
            "proprio": observation.proprio,
            "prompt": observation.prompt,
            "seeds": seeds,
            "cfg": float(cfg),
            "early_stop": False,
            "run_depth": True,
        }
        response = dict(self._roundtrip(request))
        if response.get("schema_version") != XWAM_RPC_SCHEMA_VERSION:
            raise RuntimeError("X-WAM server returned an incompatible schema")
        if not response.get("ok"):
            raise RuntimeError(str(response.get("error", "X-WAM generation failed")))
        samples = tuple(
            XWAMGeneratedSample.from_payload(payload)
            for payload in response.get("samples", ())
        )
        if tuple(sample.generation_seed for sample in samples) != seeds:
            raise RuntimeError("X-WAM server changed seed order or omitted a sample")
        return build_candidate_pool(observation, samples)


def save_candidate_pool(output_dir: Path, pool: XWAMCandidatePool) -> dict[str, Any]:
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays_path = output_dir / "xwam_paired_candidates.npz"
    np.savez_compressed(
        arrays_path,
        candidate_ids=np.asarray(
            [source.execution_candidate.candidate_id for source in pool.sources]
        ),
        generation_seeds=np.asarray(
            [sample.generation_seed for sample in pool.samples], dtype=np.uint32
        ),
        relative_actions=np.stack(
            [sample.relative_actions for sample in pool.samples]
        ),
        absolute_ee_actions=np.stack(
            [source.absolute_ee_actions for source in pool.sources]
        ),
        predicted_proprios=np.stack(
            [sample.predicted_proprios for sample in pool.samples]
        ),
        rgb_futures=np.stack([sample.rgb_futures for sample in pool.samples]),
        depth_futures=np.stack([sample.depth_futures for sample in pool.samples]),
    )
    rows = []
    for source, sample in zip(pool.sources, pool.samples, strict=True):
        rows.append(
            {
                "candidate_id": source.execution_candidate.candidate_id,
                "generation_seed": sample.generation_seed,
                "relative_action_sha256": source.relative_action_sha256,
                "absolute_ee_sha256": source.absolute_ee_sha256,
                **sample.digests(),
            }
        )
    manifest = {
        "schema_version": XWAM_RPC_SCHEMA_VERSION,
        "candidate_count": len(pool.sources),
        "pairing_invariant": "candidate_id_and_generation_seed",
        "early_stop": False,
        "run_depth": True,
        "arrays_path": str(arrays_path),
        "arrays_sha256": array_sha256(np.frombuffer(arrays_path.read_bytes(), dtype=np.uint8)),
        "samples": rows,
    }
    manifest_path = output_dir / "xwam_paired_candidates_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def load_candidate_pool(
    output_dir: Path,
    observation: XWAMObservation,
) -> XWAMCandidatePool:
    """Restore one persisted pool and reject any pairing or digest drift."""
    output_dir = output_dir.expanduser().resolve()
    manifest_path = output_dir / "xwam_paired_candidates_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing X-WAM pool manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != XWAM_RPC_SCHEMA_VERSION:
        raise ValueError("Persisted X-WAM pool uses an incompatible schema")
    if manifest.get("early_stop") is not False or manifest.get("run_depth") is not True:
        raise ValueError("Persisted X-WAM pool violates the required generation contract")

    arrays_path = Path(manifest["arrays_path"]).expanduser().resolve()
    if not arrays_path.is_file():
        raise FileNotFoundError(f"Missing X-WAM pool arrays: {arrays_path}")
    observed_arrays_digest = array_sha256(
        np.frombuffer(arrays_path.read_bytes(), dtype=np.uint8)
    )
    if observed_arrays_digest != manifest.get("arrays_sha256"):
        raise ValueError("Persisted X-WAM pool array digest does not match its manifest")

    with np.load(arrays_path, allow_pickle=False) as payload:
        candidate_ids = tuple(str(value) for value in payload["candidate_ids"])
        generation_seeds = np.asarray(payload["generation_seeds"], dtype=np.int64)
        relative_actions = np.asarray(payload["relative_actions"], dtype=np.float32)
        absolute_ee_actions = np.asarray(payload["absolute_ee_actions"], dtype=np.float64)
        predicted_proprios = np.asarray(payload["predicted_proprios"], dtype=np.float32)
        rgb_futures = np.asarray(payload["rgb_futures"], dtype=np.uint8)
        depth_futures = np.asarray(payload["depth_futures"], dtype=np.uint8)
    candidate_count = int(manifest["candidate_count"])
    if any(
        value.shape[0] != candidate_count
        for value in (
            generation_seeds,
            relative_actions,
            absolute_ee_actions,
            predicted_proprios,
            rgb_futures,
            depth_futures,
        )
    ) or len(candidate_ids) != candidate_count:
        raise ValueError("Persisted X-WAM pool arrays do not share one candidate axis")

    samples = tuple(
        XWAMGeneratedSample(
            generation_seed=int(generation_seeds[index]),
            relative_actions=np.ascontiguousarray(relative_actions[index]),
            predicted_proprios=np.ascontiguousarray(predicted_proprios[index]),
            rgb_futures=np.ascontiguousarray(rgb_futures[index]),
            depth_futures=np.ascontiguousarray(depth_futures[index]),
        )
        for index in range(candidate_count)
    )
    pool = build_candidate_pool(observation, samples)
    rows = tuple(manifest.get("samples", ()))
    if len(rows) != candidate_count:
        raise ValueError("Persisted X-WAM pool manifest sample count is inconsistent")
    for index, (source, sample, row) in enumerate(
        zip(pool.sources, pool.samples, rows, strict=True)
    ):
        candidate_id = source.execution_candidate.candidate_id
        if candidate_ids[index] != candidate_id or row.get("candidate_id") != candidate_id:
            raise ValueError("Persisted X-WAM candidate order or identity changed")
        expected = {
            "generation_seed": sample.generation_seed,
            "relative_action_sha256": source.relative_action_sha256,
            "absolute_ee_sha256": source.absolute_ee_sha256,
            **sample.digests(),
        }
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Persisted X-WAM sample digest mismatch for {candidate_id}")
        if array_sha256(absolute_ee_actions[index]) != source.absolute_ee_sha256:
            raise ValueError(f"Persisted X-WAM execution action drift for {candidate_id}")
    return pool
