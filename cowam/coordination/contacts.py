"""Contact-delta features that avoid treating RoboTwin resting contacts as collisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ContactPair = tuple[str, str]


def canonical_pair(contact: Mapping[str, Any]) -> ContactPair:
    return tuple(sorted((str(contact["body_a"]), str(contact["body_b"]))))


@dataclass(frozen=True, slots=True)
class ContactBaseline:
    impulse_by_pair: Mapping[ContactPair, float]

    @classmethod
    def from_contacts(cls, contacts: Sequence[Mapping[str, Any]]) -> ContactBaseline:
        impulses: dict[ContactPair, float] = {}
        for contact in contacts:
            pair = canonical_pair(contact)
            impulses[pair] = max(
                impulses.get(pair, 0.0),
                float(contact.get("impulse_l2_sum", 0.0)),
            )
        return cls(impulse_by_pair=impulses)


@dataclass(frozen=True, slots=True)
class ContactDelta:
    pair: ContactPair
    current_impulse: float
    baseline_impulse: float
    reason: str


class ContactDeltaDetector:
    def __init__(
        self,
        baseline: ContactBaseline,
        *,
        minimum_novel_impulse: float = 0.05,
        minimum_impulse_increase: float = 0.25,
        impulse_ratio: float = 3.0,
        ignored_body_tokens: tuple[str, ...] = ("wheel", "ground"),
    ) -> None:
        self.baseline = baseline
        self.minimum_novel_impulse = minimum_novel_impulse
        self.minimum_impulse_increase = minimum_impulse_increase
        self.impulse_ratio = impulse_ratio
        self.ignored_body_tokens = ignored_body_tokens

    def _ignored(self, pair: ContactPair) -> bool:
        lowered = (pair[0].lower(), pair[1].lower())
        return any(token in body for token in self.ignored_body_tokens for body in lowered)

    def detect(self, contacts: Sequence[Mapping[str, Any]]) -> tuple[ContactDelta, ...]:
        current = ContactBaseline.from_contacts(contacts).impulse_by_pair
        deltas: list[ContactDelta] = []
        for pair, impulse in current.items():
            if self._ignored(pair):
                continue
            baseline_impulse = float(self.baseline.impulse_by_pair.get(pair, 0.0))
            if pair not in self.baseline.impulse_by_pair:
                if impulse >= self.minimum_novel_impulse:
                    deltas.append(ContactDelta(pair, impulse, 0.0, "novel_pair"))
                continue
            increase = impulse - baseline_impulse
            ratio = impulse / max(baseline_impulse, 1e-8)
            if increase >= self.minimum_impulse_increase and ratio >= self.impulse_ratio:
                deltas.append(
                    ContactDelta(pair, impulse, baseline_impulse, "baseline_impulse_increase")
                )
        return tuple(sorted(deltas, key=lambda delta: delta.pair))
