"""One source of truth for the seven non-empty RGB/depth/gaze subsets.

``text`` is what the assistant emits inside ``<mod>...</mod>``. ``modalities`` is
the physical input order.  The latter is always canonical probe-family order
RGB -> depth -> gaze, even where the human-readable label says Gaze+Depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


MODALITY_ORDER = ("rgb", "depth", "gaze")
MODALITY_INDEX = {name: idx for idx, name in enumerate(MODALITY_ORDER)}
HARNESS_NAME = {"rgb": "rgb", "depth": "depth", "gaze": "foveated"}


@dataclass(frozen=True)
class Choice:
    label: str
    text: str
    modalities: tuple[str, ...]


# Stable order: the original five choices first, followed by the two v2 additions.
CHOICES = (
    Choice("RGB", "rgb", ("rgb",)),
    Choice("Depth", "depth", ("depth",)),
    Choice("Gaze", "gaze", ("gaze",)),
    Choice("RGB+Depth", "rgb+depth", ("rgb", "depth")),
    Choice("Gaze+Depth", "gaze+depth", ("depth", "gaze")),
    Choice("RGB+Gaze", "rgb+gaze", ("rgb", "gaze")),
    Choice("RGB+Gaze+Depth", "rgb+gaze+depth", ("rgb", "depth", "gaze")),
)

LABELS = tuple(choice.label for choice in CHOICES)
TEXT_CHOICES = tuple(choice.text for choice in CHOICES)
_BY_LABEL = {choice.label: choice for choice in CHOICES}
_BY_TEXT = {choice.text: choice for choice in CHOICES}

# Accept common/order-equivalent spellings at inference, but emit only ``Choice.text``.
_TEXT_ALIASES = {
    "depth+rgb": "rgb+depth",
    "depth+gaze": "gaze+depth",
    "gaze+rgb": "rgb+gaze",
    "rgb+depth+gaze": "rgb+gaze+depth",
    "rgb+gaze+depth": "rgb+gaze+depth",
    "depth+rgb+gaze": "rgb+gaze+depth",
    "depth+gaze+rgb": "rgb+gaze+depth",
    "gaze+rgb+depth": "rgb+gaze+depth",
    "gaze+depth+rgb": "rgb+gaze+depth",
}


def _choice(value: str) -> Choice:
    raw = str(value).strip()
    if raw in _BY_LABEL:
        return _BY_LABEL[raw]
    text = _TEXT_ALIASES.get(raw.lower(), raw.lower())
    if text not in _BY_TEXT:
        raise KeyError(f"unknown modality choice {value!r}; legal choices: {TEXT_CHOICES}")
    return _BY_TEXT[text]


def canonical_text(value: str) -> str:
    return _choice(value).text


def label_for(value: str) -> str:
    return _choice(value).label


def modalities_for(value: str) -> tuple[str, ...]:
    return _choice(value).modalities


def modality_indices_for(value: str) -> tuple[int, ...]:
    return tuple(MODALITY_INDEX[name] for name in modalities_for(value))


def contribution_configs() -> dict[str, list[str]]:
    """Label -> scorer modality names, in canonical physical order."""
    return {
        choice.label: [HARNESS_NAME[name] for name in choice.modalities]
        for choice in CHOICES
    }


def pick_contribution(
    contrib: Mapping[str, float | None] | None,
    eps: float = 0.001,
    cost_per_extra_modality: float = 0.0,
) -> str:
    """Pick the best legal label, preferring RGB unless it is beaten by ``eps``.

    ``cost_per_extra_modality`` is deliberately optional and defaults to the exact
    v1 policy. Raw contributions remain in the label artifact, so this policy can
    be changed without rescoring the model.
    """
    valid = {
        label: float(value)
        for label, value in (contrib or {}).items()
        if label in _BY_LABEL and value is not None
    }
    if not valid:
        return "RGB"

    def utility(label: str) -> float:
        extra = len(_BY_LABEL[label].modalities) - 1
        return valid[label] - cost_per_extra_modality * extra

    best = max((label for label in LABELS if label in valid), key=utility)
    if best == "RGB" or "RGB" not in valid:
        return best
    return best if utility(best) - utility("RGB") >= eps else "RGB"
