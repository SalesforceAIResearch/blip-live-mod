"""Replace Exo frame URLs with aligned RGB/depth MP4s and sparse selector labels.

Every original record and interaction-loss flag is retained. Only clean Exo
events present in the separate contribution-label artifact gain modality loss;
all other turns keep the prior don't-care modality mask. A turn predicts which
of RGB, depth, or RGB+depth will be fed on the next turn.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import random
import re

from training.data.output import new_jsonl
from modality_selection.choices import modalities_for, modality_indices_for, pick_contribution


VIDEO_CONTEXT = '<VIDEO_CONTEXT>'
MOD_TAG = re.compile(r'^(</[^>]+>) <mod>[^<]+</mod>(.*)$', re.DOTALL)
THREE_CHOICES = {'RGB', 'Depth', 'RGB+Depth'}


def paired_manifest_frames(rgb_manifest: dict, depth_manifest: dict,
                           expected_clips: int = 7873) -> dict[str, int]:
    rgb = {entry['url']: int(entry['source_frames']) for entry in rgb_manifest['clips']}
    depth = {entry['url']: int(entry['source_frames']) for entry in depth_manifest['clips']}
    if (rgb != depth or len(rgb) != expected_clips or rgb_manifest.get('fps') != 4
            or depth_manifest.get('fps') != 4):
        raise ValueError(f'RGB/depth manifests must contain the same {expected_clips} four-fps clips')
    return rgb


def clean_scores(label: dict, turn_by_second: dict[int, int], eps: float,
                 min_choice_margin: float, min_visual_gain: float) -> tuple[dict[int, str], set[int]]:
    """Return confident fed modalities and their turn indices, never guessing."""
    fed = {}
    valid = set()
    qturn = int(label['qturn'])
    for row in label['window']:
        second = int(row['t'])
        if second <= qturn or second not in turn_by_second:
            continue  # cannot request a modality before the prompt is visible
        contribution = row.get('contrib') or {}
        if set(contribution) != THREE_CHOICES or any(value is None for value in contribution.values()):
            continue
        ranking = sorted((float(value) for value in contribution.values()), reverse=True)
        if ranking[0] <= min_visual_gain or ranking[0] - ranking[1] < min_choice_margin:
            continue
        choice = pick_contribution(contribution, eps=eps)
        index = turn_by_second[second]
        fed[index] = choice
        valid.add(index)
    return fed, valid


def build_record(record: dict, source_index: int, frame_counts: dict[str, int],
                 label: dict | None, args: argparse.Namespace,
                 frame_dimensions: dict[str, tuple[int, int]] | None = None) -> dict:
    out = copy.deepcopy(record)
    turns = []
    for index, message in enumerate(out['messages']):
        if message.get('role') != 'user' or not isinstance(message.get('content'), list):
            continue
        videos = [item for item in message['content'] if item.get('type') == 'video_url']
        if len(videos) != 1:
            raise ValueError(f'{record["id"]}: expected one source video per turn')
        if index + 1 >= len(out['messages']) or out['messages'][index + 1].get('role') != 'assistant':
            raise ValueError(f'{record["id"]}: user turn is not followed by an assistant turn')
        second = int(round(float(videos[0]['video_metadata']['clip_start_time'])))
        turns.append((message, out['messages'][index + 1], second, videos[0]))
    if not turns or len(out['modsel_flags']) != len(turns):
        raise ValueError(f'{record["id"]}: turn/flag count mismatch')
    clips = {video['video_url']['url'] for _user, _assistant, _second, video in turns}
    if len(clips) != 1:
        raise ValueError(f'{record["id"]}: multiple source clips in one record')
    clip = clips.pop()
    if clip not in frame_counts:
        raise KeyError(f'{record["id"]}: clip missing from media manifests: {clip}')
    frames = frame_counts[clip]
    turn_by_second = {second: i for i, (_user, _assistant, second, _video) in enumerate(turns)}
    if len(turn_by_second) != len(turns):
        raise ValueError(f'{record["id"]}: duplicate turn seconds')
    if label is not None:
        if (int(label['source_index']) != source_index
                or int(label['id']) != int(record['id']) or label['clip'] != clip
                or int(label['source_frames']) != frames
                or label.get('label_version') != 'exo-three-choice-v1'):
            raise ValueError(f'{record["id"]}: incompatible label artifact')
        labeled_fed, valid = clean_scores(label, turn_by_second, args.eps,
                                          args.min_choice_margin, args.min_visual_gain)
    else:
        labeled_fed, valid = {}, set()
    fed = ['RGB'] * len(turns)
    for index, choice in labeled_fed.items():
        fed[index] = choice
    eligible = set(valid)
    if label is not None:
        return_second = int(label['rturn']) + 1
        if return_second in turn_by_second:
            index = turn_by_second[return_second]
            if index > 0 and fed[index - 1] != 'RGB':
                eligible.add(index)  # after the answer, teach a return to cheap RGB
    targets = fed[1:] + ['RGB']
    rng = random.Random(args.seed ^ source_index)
    mids, eids, flags, strings = [], [], [], []
    for i, (user, assistant, _second, source_video) in enumerate(turns):
        modalities = modalities_for(fed[i])
        if 'gaze' in modalities:
            raise ValueError('Exo has no gaze media')
        videos = []
        for modality in modalities:
            item = copy.deepcopy(source_video)
            prefix = args.rgb_video_prefix if modality == 'rgb' else args.depth_video_prefix
            item['video_url']['url'] = f'{prefix}/{clip}.mp4'
            metadata = item['video_metadata']
            metadata['total_num_frames'] = frames
            metadata['duration'] = frames / 4
            metadata['fps'] = 4
            metadata['video_backend'] = 'decord'
            if frame_dimensions is not None:
                metadata['width'], metadata['height'] = frame_dimensions[clip]
            videos.append(item)
        others = [item for item in user['content'] if item.get('type') != 'video_url']
        user['content'] = videos + others
        for item in others:
            if item.get('type') == 'text' and VIDEO_CONTEXT in item['text']:
                item['text'] = item['text'].replace(VIDEO_CONTEXT,
                                                   VIDEO_CONTEXT * len(modalities), 1)
        mids.extend(modality_indices_for(fed[i]))
        eids.extend([i] * len(modalities))

        source_act, source_mod = record['modsel_flags'][i]
        if source_mod or bool(source_act) != bool(assistant.get('loss', True)):
            raise ValueError(f'{record["id"]}: unexpected original Exo loss mask at turn {i}')
        target_text = targets[i].lower()
        match = MOD_TAG.match(assistant['content'])
        if match is None:
            raise ValueError(f'{record["id"]}: malformed original assistant turn {i}')
        assistant['content'] = f'{match.group(1)} <mod>{target_text}</mod>{match.group(2)}'
        next_index = i + 1
        is_switch = next_index < len(turns) and targets[i] != fed[i]
        hold_rate = args.rgb_hold_rate if targets[i] == 'RGB' else args.non_rgb_hold_rate
        mod_loss = (next_index in eligible
                    and (is_switch or rng.random() < hold_rate))
        assistant['loss'] = bool(source_act) or mod_loss
        flags.append([bool(source_act), mod_loss])
        strings.append(f' <mod>{target_text}</mod>')
    out['mop_modality_ids'] = mids
    out['mop_example_ids'] = eids
    out['modsel_flags'] = flags
    out['modsel_strings'] = strings
    out['modsel_version'] = 'exo-three-choice-v1'
    out['exo_video_format'] = 'paired-rgb-depth-mp4-4fps'
    out['exo_source_index'] = source_index
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--rgb-manifest', type=Path, required=True)
    parser.add_argument('--depth-manifest', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True, help='validated Exo three-choice contribution JSONL')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--only-labeled', action='store_true', help='pilot: emit only labeled records')
    parser.add_argument('--limit', type=int, help='pilot: stop after N emitted records')
    parser.add_argument('--eps', type=float, default=0.001)
    parser.add_argument('--min-choice-margin', type=float, default=0.003)
    parser.add_argument('--min-visual-gain', type=float, default=0.0,
                        help='require the best image-conditioned answer score to beat text-only')
    parser.add_argument('--rgb-hold-rate', type=float, default=0.027)
    parser.add_argument('--non-rgb-hold-rate', type=float, default=0.108)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--expected-clips', type=int, default=7873)
    parser.add_argument('--expected-records', type=int, default=9431)
    parser.add_argument('--rgb-video-prefix', default='llava_rgb_4fps')
    parser.add_argument('--depth-video-prefix', default='llava_depth_4fps')
    parser.add_argument('--use-rgb-manifest-size', action='store_true',
                        help='set training metadata to the encoded RGB dimensions')
    args = parser.parse_args()
    if args.only_labeled and args.labels is None:
        raise ValueError('--only-labeled requires --labels')
    if (args.eps < 0 or args.min_choice_margin < 0 or args.min_visual_gain < 0
            or args.limit is not None and args.limit < 1
            or not 0 <= args.rgb_hold_rate <= 1 or not 0 <= args.non_rgb_hold_rate <= 1):
        raise ValueError('invalid sampling or confidence parameters')
    with args.rgb_manifest.open() as handle:
        rgb_manifest = json.load(handle)
    with args.depth_manifest.open() as handle:
        depth_manifest = json.load(handle)
    frame_counts = paired_manifest_frames(rgb_manifest, depth_manifest, args.expected_clips)
    frame_dimensions = None
    if args.use_rgb_manifest_size:
        frame_dimensions = {
            entry['url']: (int(entry['width']), int(entry['height']))
            for entry in rgb_manifest['clips']
        }
        depth_dimensions = {
            entry['url']: (int(entry['width']), int(entry['height']))
            for entry in depth_manifest['clips']
        }
        if (set(frame_dimensions) != set(frame_counts)
                or frame_dimensions != depth_dimensions
                or any(min(size) < 1 for size in frame_dimensions.values())):
            raise ValueError('RGB/depth manifests lack identical valid encoded sizes')
    labels = {}
    if args.labels is not None:
        with args.labels.open() as handle:
            for line in handle:
                label = json.loads(line)
                key = int(label['source_index'])
                if key in labels:
                    raise ValueError(f'duplicate label record {key}')
                labels[key] = label
    counts = Counter()
    seen_labels = set()
    with args.src.open() as source, new_jsonl(args.out) as output:
        for source_index, line in enumerate(source):
            record = json.loads(line)
            label = labels.get(source_index)
            if args.only_labeled and label is None:
                continue
            converted = build_record(record, source_index, frame_counts, label, args,
                                     frame_dimensions=frame_dimensions)
            output.write(json.dumps(converted) + '\n')
            counts['records'] += 1
            counts['turns'] += len(converted['modsel_flags'])
            counts['act_loss'] += sum(act for act, _mod in converted['modsel_flags'])
            counts['mod_loss'] += sum(mod for _act, mod in converted['modsel_flags'])
            counts['non_rgb_inputs'] += sum(mid != 0 for mid in converted['mop_modality_ids'])
            if label is not None:
                seen_labels.add(source_index)
            if args.limit is not None and counts['records'] >= args.limit:
                break
        if not args.only_labeled and counts['records'] != args.expected_records:
            raise ValueError(f'expected to retain all {args.expected_records} Exo records, got {counts["records"]}')
        if not args.only_labeled and seen_labels != set(labels):
            raise ValueError(f'{len(set(labels) - seen_labels)} labels did not match source records')
    print(f'wrote {args.out}: {dict(counts)}; labeled records={len(seen_labels)}', flush=True)


if __name__ == '__main__':
    main()
