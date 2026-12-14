"""Build Ego-TimeQA predict-next inputs and independent interaction/selection targets."""
from __future__ import annotations

import argparse
import copy
import json
import random

from training.data.output import new_jsonl
from training.labels.ego_event import parse_sample, scorable
from modality_selection.choices import (
    LABELS,
    canonical_text,
    modalities_for,
    modality_indices_for,
    pick_contribution,
)


VIDEO_CONTEXT = "<VIDEO_CONTEXT>"
PROBE_CONTEXT = "<PROBE_CONTEXT>"
MOD_DIR = {"rgb": "ego_timeqa", "depth": "ego_timeqa_depth", "gaze": "ego_timeqa_foveated"}
DEFAULT = "RGB"


def pick(contrib, eps=0.001, cost_per_extra_modality=0.0):
    return pick_contribution(
        contrib,
        eps=eps,
        cost_per_extra_modality=cost_per_extra_modality,
    )


def split_turns(msgs):
    """Return ``(user, assistant, second)`` for each proactive turn."""
    turns = []
    for i, msg in enumerate(msgs):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        videos = [item for item in msg["content"] if item.get("type") == "video_url"]
        if not videos:
            continue
        if i + 1 >= len(msgs) or msgs[i + 1].get("role") != "assistant":
            raise ValueError("user turn without assistant reply")
        if len(videos) != 1:
            raise ValueError("source jsonl must be RGB-only (one video per turn)")
        second = int(round(float(videos[0]["video_metadata"]["clip_start_time"])))
        turns.append((msg, msgs[i + 1], second))
    return turns


def _check_complete_labels(lab):
    missing = []
    for window in lab.get("window", []):
        contrib = window.get("contrib") or {}
        absent = [label for label in LABELS if label not in contrib]
        if absent:
            missing.append((window.get("t"), absent))
    if missing:
        turn, absent = missing[0]
        raise ValueError(
            f"sample {lab.get('id')} has incomplete seven-choice labels at turn {turn}: "
            f"missing scores for {absent}"
        )


def fed_schedule(turns, lab, eps, cost_per_extra_modality=0.0, require_complete=True):
    """Choice label fed at each turn; ``(qturn, rturn]`` uses scored labels."""
    fed = [DEFAULT] * len(turns)
    if lab is None:
        return fed
    if require_complete:
        _check_complete_labels(lab)
    by_t = {int(window["t"]): window for window in lab["window"]}
    qturn, rturn = int(lab["qturn"]), int(lab["rturn"])
    for i, (_, _, second) in enumerate(turns):
        if qturn < second <= rturn and second in by_t:
            fed[i] = pick(
                by_t[second].get("contrib") or {},
                eps=eps,
                cost_per_extra_modality=cost_per_extra_modality,
            )
    return fed


def build_record(
    rec,
    lab,
    eps,
    hold_rate,
    rng,
    non_rgb_hold_rate=None,
    cost_per_extra_modality=0.0,
    require_complete=True,
):
    msgs = copy.deepcopy(rec["messages"])
    turns = split_turns(msgs)
    if not turns:
        return None
    fed = fed_schedule(
        turns,
        lab,
        eps,
        cost_per_extra_modality=cost_per_extra_modality,
        require_complete=require_complete,
    )
    targets = fed[1:] + [DEFAULT]
    if non_rgb_hold_rate is None:
        non_rgb_hold_rate = hold_rate

    modality_ids, example_ids, flags, strings = [], [], [], []
    for i, (user_msg, assistant_msg, _second) in enumerate(turns):
        fed_modalities = modalities_for(fed[i])
        source_video = [
            item for item in user_msg["content"] if item.get("type") == "video_url"
        ][0]
        clip = source_video["video_url"]["url"]
        videos = []
        for modality in fed_modalities:
            video = copy.deepcopy(source_video)
            video["video_url"]["url"] = f"{MOD_DIR[modality]}/{clip}"
            videos.append(video)
        others = [item for item in user_msg["content"] if item.get("type") != "video_url"]
        user_msg["content"] = videos + others
        for item in user_msg["content"]:
            if item.get("type") == "text" and VIDEO_CONTEXT in item["text"]:
                item["text"] = item["text"].replace(
                    VIDEO_CONTEXT, VIDEO_CONTEXT * len(fed_modalities), 1
                )

        modality_ids.extend(modality_indices_for(fed[i]))
        example_ids.extend([i] * len(fed_modalities))

        target_text = canonical_text(targets[i])
        content = assistant_msg["content"]
        if not isinstance(content, str) or not content.startswith("</"):
            raise ValueError(f"unexpected assistant turn: {content!r}")
        head, sep, tail = content.partition(" ")
        assistant_msg["content"] = (
            f"{head} <mod>{target_text}</mod>" + (f" {tail}" if sep and tail else "")
        )

        act_loss = bool(assistant_msg.get("loss", True))
        is_switch = i < len(turns) - 1 and targets[i] != fed[i]
        target_hold_rate = non_rgb_hold_rate if targets[i] != DEFAULT else hold_rate
        mod_loss = is_switch or rng.random() < target_hold_rate
        assistant_msg["loss"] = act_loss or mod_loss
        flags.append([act_loss, mod_loss])
        strings.append(f" <mod>{target_text}</mod>")

    out = {
        key: value
        for key, value in rec.items()
        if key not in ("messages", "mop_modality_ids", "mop_example_ids")
    }
    out.update(
        messages=msgs,
        mop_modality_ids=modality_ids,
        mop_example_ids=example_ids,
        modsel_flags=flags,
        modsel_strings=strings,
        modsel_version="seven-choice-v2",
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--eps", type=float, default=0.001)
    parser.add_argument("--cost-per-extra-modality", type=float, default=0.0)
    parser.add_argument("--hold-rate", type=float, default=0.027)
    parser.add_argument(
        "--non-rgb-hold-rate",
        type=float,
        default=None,
        help="hold supervision rate for non-RGB targets (default: --hold-rate)",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    non_rgb_hold_rate = (
        args.hold_rate if args.non_rgb_hold_rate is None else args.non_rgb_hold_rate
    )
    for name, value in (
        ("--hold-rate", args.hold_rate),
        ("--non-rgb-hold-rate", non_rgb_hold_rate),
    ):
        if not 0.0 <= value <= 1.0:
            parser.error(f"{name} must be between 0 and 1, got {value}")

    labels = {}
    with open(args.labels) as handle:
        for line in handle:
            label = json.loads(line)
            key = int(label["id"])
            if key in labels:
                raise ValueError(f"Duplicate teacher scores for {key}")
            labels[key] = label

    rng = random.Random(args.seed)
    n_records = n_labeled = supervised = eligible = 0
    distribution = {}
    with open(args.src) as source, new_jsonl(args.out) as output:
        for line in source:
            if not line.strip():
                continue
            rec = json.loads(line)
            event = parse_sample(rec)
            lab = labels.pop(event["id"], None)
            if scorable(event):
                if lab is None:
                    raise ValueError(f"Missing teacher scores for eligible Ego sample {event['id']}")
                for key in ("clip", "query", "answer", "qturn", "rturn"):
                    if lab.get(key) != event[key]:
                        raise ValueError(f"Teacher scores for {event['id']} differ from source {key}")
                times = [row["t"] for row in lab["window"]]
                if times != list(range(event["qturn"], event["rturn"] + 1)):
                    raise ValueError(f"Incomplete teacher score window for {event['id']}")
            elif lab is not None:
                raise ValueError(f"Unexpected scores for ineligible Ego sample {event['id']}")
            converted = build_record(
                rec,
                lab,
                args.eps,
                args.hold_rate,
                rng,
                non_rgb_hold_rate=non_rgb_hold_rate,
                cost_per_extra_modality=args.cost_per_extra_modality,
            )
            if converted is None:
                continue
            output.write(json.dumps(converted) + "\n")
            n_records += 1
            n_labeled += lab is not None
            for string in converted["modsel_strings"]:
                distribution[string] = distribution.get(string, 0) + 1
            supervised += sum(mod for _act, mod in converted["modsel_flags"])
            eligible += len(converted["modsel_flags"])

        if labels:
            raise ValueError(f"Scores for {len(labels)} IDs absent from the source")

    total = sum(distribution.values()) or 1
    pretty = {
        key.strip(): f"{100 * value / total:.1f}%"
        for key, value in sorted(distribution.items(), key=lambda item: -item[1])
    }
    print(f"wrote {n_records} records ({n_labeled} labeled) -> {args.out}")
    print("emitted modality targets:", pretty)
    print(
        f"hold supervision rates: rgb={args.hold_rate:.3%}, "
        f"non-rgb={non_rgb_hold_rate:.3%}"
    )
    print(f"modality-supervised turns: {supervised}/{eligible} ({100 * supervised/max(eligible, 1):.1f}%)")


if __name__ == "__main__":
    main()
