"""Shared definitions for Phase-2 modality selection."""

from .choices import (
    CHOICES,
    LABELS,
    TEXT_CHOICES,
    Choice,
    canonical_text,
    contribution_configs,
    label_for,
    modalities_for,
    modality_indices_for,
    pick_contribution,
)
from .token_trie import common_prefix_length, constrained_decode

__all__ = [
    "CHOICES",
    "LABELS",
    "TEXT_CHOICES",
    "Choice",
    "canonical_text",
    "contribution_configs",
    "label_for",
    "modalities_for",
    "modality_indices_for",
    "pick_contribution",
    "common_prefix_length",
    "constrained_decode",
]
