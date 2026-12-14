"""Audit Exo scorer shards against the source, then merge them atomically."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from training.data.output import new_jsonl
from training.labels.exo_three_choice_labels import CHOICES, parse_single_event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--depth-manifest', type=Path, required=True)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument("--nshards", type=int, default=8)
    args = parser.parse_args()
    if args.nshards < 1:
        parser.error("--nshards must be positive")

    with args.depth_manifest.open() as handle:
        manifest = json.load(handle)
    frames = {clip['url']: int(clip['source_frames']) for clip in manifest['clips']}
    expected = {}
    for source_index, line in enumerate(args.src.open()):
        event = parse_single_event(json.loads(line), source_index)
        if event is not None and event['rturn'] * 4 + 2 < frames[event['clip']]:
            expected[source_index] = event
    actual = {}
    counts = Counter()
    for shard in range(args.nshards):
        path = args.shards / f'labels_shard{shard:02d}.jsonl'
        with path.open() as handle:
            for line_no, line in enumerate(handle, 1):
                label = json.loads(line)
                index = int(label['source_index'])
                if index in actual or index % args.nshards != shard or index not in expected:
                    raise ValueError(f'invalid or duplicate source_index {index} in {path}:{line_no}')
                event = expected[index]
                if (any(label[key] != event[key] for key in ('id', 'clip', 'query', 'answer', 'qturn', 'rturn'))
                        or label['source_frames'] != frames[event['clip']]
                        or label['label_version'] != 'exo-three-choice-v1'
                        or len(label['window']) != event['rturn'] - event['qturn'] + 1):
                    raise ValueError(f'incompatible label at source_index {index}')
                for offset, row in enumerate(label['window']):
                    if (int(row['t']) != event['qturn'] + offset
                            or int(row['frame_index']) != int(row['t']) * 4 + 2
                            or set(row['contrib']) != set(CHOICES)
                            or any(value is None or not math.isfinite(float(value))
                                   for value in row['contrib'].values())):
                        raise ValueError(f'invalid score for source_index {index} offset {offset}')
                    counts['scored_turns'] += 1
                actual[index] = label
                counts['labeled_records'] += 1
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(f'label coverage mismatch: missing={len(missing)} {missing[:5]}, '
                         f'extra={len(extra)} {extra[:5]}')
    with new_jsonl(args.out) as output:
        for index in sorted(actual):
            output.write(json.dumps(actual[index]) + '\n')
    print(f'validated and merged {dict(counts)} from {args.nshards} shards -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
