import pytest

from modality_selection.choices import (
    LABELS,
    TEXT_CHOICES,
    canonical_text,
    contribution_configs,
    modalities_for,
    modality_indices_for,
    pick_contribution,
)
from modality_selection.token_trie import constrained_decode


def test_all_nonempty_subsets_are_present_once():
    assert len(LABELS) == len(TEXT_CHOICES) == 7
    assert {modalities_for(text) for text in TEXT_CHOICES} == {
        ("rgb",),
        ("depth",),
        ("gaze",),
        ("rgb", "depth"),
        ("depth", "gaze"),
        ("rgb", "gaze"),
        ("rgb", "depth", "gaze"),
    }


@pytest.mark.parametrize(
    ("text", "indices"),
    [
        ("rgb", (0,)),
        ("gaze+depth", (1, 2)),
        ("rgb+gaze", (0, 2)),
        ("rgb+gaze+depth", (0, 1, 2)),
        ("rgb+depth+gaze", (0, 1, 2)),
    ],
)
def test_physical_order_is_canonical(text, indices):
    assert modality_indices_for(text) == indices


def test_aliases_normalize_to_one_emitted_spelling():
    assert canonical_text("depth+gaze") == "gaze+depth"
    assert canonical_text("gaze+depth+rgb") == "rgb+gaze+depth"


def test_contribution_configs_use_scorer_gaze_name():
    configs = contribution_configs()
    assert configs["Gaze+Depth"] == ["depth", "foveated"]
    assert configs["RGB+Gaze"] == ["rgb", "foveated"]
    assert configs["RGB+Gaze+Depth"] == ["rgb", "depth", "foveated"]


@pytest.mark.parametrize("winner", LABELS)
def test_each_choice_can_win(winner):
    contrib = {label: 0.0 for label in LABELS}
    contrib[winner] = 0.01
    assert pick_contribution(contrib) == winner


def test_epsilon_and_cost_prior():
    contrib = {"RGB": 0.1, "RGB+Gaze+Depth": 0.1009}
    assert pick_contribution(contrib, eps=0.001) == "RGB"
    contrib["RGB+Gaze+Depth"] = 0.102
    assert pick_contribution(contrib, eps=0.001) == "RGB+Gaze+Depth"
    assert pick_contribution(contrib, eps=0.001, cost_per_extra_modality=0.001) == "RGB"


def test_token_trie_handles_nested_rgb_combinations():
    candidates = {
        "rgb": (1, 2, 9),
        "rgb+depth": (1, 2, 3, 4, 9),
        "rgb+gaze": (1, 2, 3, 5, 9),
        "rgb+gaze+depth": (1, 2, 3, 5, 6, 4, 9),
    }
    target = candidates["rgb+gaze+depth"]

    def choose(prefix, legal):
        return target[len(prefix)]

    assert constrained_decode(candidates, choose) == "rgb+gaze+depth"
