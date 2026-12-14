"""Score RGB, depth and their pair on unambiguous LLaVA-Exo question/answer windows."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time

from PIL import Image

from training.labels import teacher as H
from training.labels.checkpoint import completed_indices

from modality_selection.choices import pick_contribution


CHOICES = {
    'RGB': (('rgb',), (0,)),
    'Depth': (('depth',), (1,)),
    'RGB+Depth': (('rgb', 'depth'), (0, 1)),
}
MOD_TAG = re.compile(r'^</Response>(?: <mod>[^<]+</mod>)?\s*(.*)$', re.DOTALL)


def parse_single_event(record: dict, source_index: int) -> dict | None:
    """Return one clean Q/A event, or None if its supervision is ambiguous."""
    prompts = []
    responses = []
    clip = None
    turn = None
    for message in record['messages']:
        content = message.get('content')
        if message.get('role') == 'user' and isinstance(content, list):
            videos = [item for item in content if item.get('type') == 'video_url']
            if len(videos) != 1:
                return None
            url = videos[0]['video_url']['url']
            if clip is not None and url != clip:
                return None
            clip = url
            turn = int(round(float(videos[0]['video_metadata']['clip_start_time'])))
            for item in content:
                if item.get('type') == 'text':
                    query = (item['text'].replace('<VIDEO_CONTEXT>', '')
                             .replace('<PROBE_CONTEXT>', '').strip())
                    if query:
                        prompts.append((turn, query))
        elif message.get('role') == 'assistant' and isinstance(content, str):
            match = MOD_TAG.match(content)
            if match:
                responses.append((turn, match.group(1).strip()))
    if (len(prompts) != 1 or len(responses) != 1 or not responses[0][1]
            or prompts[0][0] > responses[0][0]):
        return None
    return {'id': int(record['id']), 'source_index': source_index, 'clip': clip,
            'query': prompts[0][1], 'answer': responses[0][1],
            'qturn': prompts[0][0], 'rturn': responses[0][0]}


def image_items(images: tuple[Image.Image, ...]) -> list[dict]:
    return [{'type': 'image', 'image': image, 'min_pixels': 28 * 28,
             'max_pixels': H.FRAME_MAX_PIXELS} for image in images]


def score_event(event: dict, model: dict, args: argparse.Namespace, frames: int) -> dict:
    from decord import VideoReader

    query, answer = event['query'], event['answer']
    H.set_mop_eval(model, (0,))
    blind = [{'role': 'system', 'content': H.SYSTEM},
             {'role': 'user', 'content': [{'type': 'text',
                                          'text': f'Question: "{query}"'}]}]
    baseline = H._answer_seqprob(model, blind, answer)
    if not math.isfinite(baseline):
        raise RuntimeError(f'{event["id"]}: nonfinite text-only score')
    clip = event['clip']
    depth_path = args.depth_root / f'{clip}.mp4'
    reader = VideoReader(str(depth_path), num_threads=1)
    if len(reader) != frames:
        raise RuntimeError(f'{clip}: depth MP4 frame count changed ({len(reader)} != {frames})')
    rgb_reader = None
    if args.rgb_video_root is not None:
        rgb_reader = VideoReader(str(args.rgb_video_root / f'{clip}.mp4'), num_threads=1)
        if len(rgb_reader) != frames:
            raise RuntimeError(f'{clip}: RGB MP4 frame count changed ({len(rgb_reader)} != {frames})')
    window = []
    for turn in range(event['qturn'], event['rturn'] + 1):
        index = turn * 4 + 2  # zero-based middle frame of the one-second turn
        if index >= frames:
            raise RuntimeError(f'{clip}: middle frame {index} is out of range ({frames})')
        if rgb_reader is None:
            rgb_path = args.rgb_root / clip / f'{index + 1:08d}.jpg'
            with Image.open(rgb_path) as source:
                rgb = source.convert('RGB').copy()
        else:
            rgb = Image.fromarray(rgb_reader[index].asnumpy()).convert('RGB')
        depth_array = reader[index].asnumpy()
        if depth_array.shape[0] < rgb.height or depth_array.shape[1] < rgb.width:
            raise RuntimeError(f'{clip}: depth frame is smaller than RGB frame at {index}')
        depth = Image.fromarray(depth_array[:rgb.height, :rgb.width]).convert('RGB')
        contribution = {}
        scores = {}
        for label, (modalities, indices) in CHOICES.items():
            H.set_mop_eval(model, indices)
            images = tuple(rgb if modality == 'rgb' else depth for modality in modalities)
            content = ([{'type': 'text', 'text': f'<{turn}s-{turn + 1}s>'}]
                       + image_items(images)
                       + [{'type': 'text', 'text': f'Question: "{query}"'}])
            messages = [{'role': 'system', 'content': H.SYSTEM},
                        {'role': 'user', 'content': content}]
            score = H._answer_seqprob(model, messages, answer)
            scores[label] = round(score, 6) if math.isfinite(score) else None
            contribution[label] = round(score - baseline, 6) if math.isfinite(score) else None
        winner = pick_contribution(contribution, eps=args.eps)
        window.append({'t': turn, 'frame_index': index, 'contrib': contribution,
                       'score': scores, 'argmax': winner})
    return {**event, 'source_frames': frames, 'baseline': round(baseline, 6),
            'label_version': 'exo-three-choice-v1', 'scorer': args.model,
            'window': window}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    rgb = parser.add_mutually_exclusive_group(required=True)
    rgb.add_argument('--rgb-root', type=Path, help='4-fps source JPEG directories used for the paper')
    rgb.add_argument('--rgb-video-root', type=Path,
                        help='read the exact aligned four-fps RGB MP4 instead of source JPEGs')
    parser.add_argument('--depth-root', type=Path, required=True)
    parser.add_argument('--depth-manifest', type=Path, required=True)
    parser.add_argument('--expected-clips', type=int, default=7873)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--nshards', type=int, default=1)
    parser.add_argument('--limit', type=int, help='maximum new records in this run')
    parser.add_argument('--max-window', type=int, help='skip longer Q/A windows (pilot selection)')
    parser.add_argument('--skip-missing-clips', action='store_true',
                        help='pilot only: ignore records outside a subset depth manifest')
    parser.add_argument('--eps', type=float, default=0.001)
    parser.add_argument("--device", default="auto", help="HF device map; use cpu for a short SDPA check")
    args = parser.parse_args()
    if args.nshards < 1 or not 0 <= args.shard < args.nshards or args.eps < 0:
        raise ValueError('invalid shard or epsilon')
    if args.limit is not None and args.limit < 1:
        raise ValueError('--limit must be positive')
    with args.depth_manifest.open() as handle:
        manifest = json.load(handle)
    frame_counts = {item['url']: int(item['source_frames']) for item in manifest['clips']}
    if len(frame_counts) != args.expected_clips:
        raise ValueError(f'depth manifest clip count {len(frame_counts)} != {args.expected_clips}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    completed = completed_indices(args.out, "source_index")
    events = []
    for source_index, line in enumerate(args.src.open()):
        event = parse_single_event(json.loads(line), source_index)
        if (event is None or source_index in completed
                or source_index % args.nshards != args.shard):
            continue
        if event['clip'] not in frame_counts:
            if args.skip_missing_clips:
                continue
            raise KeyError(f'clip missing from depth manifest: {event["clip"]}')
        length = event['rturn'] - event['qturn'] + 1
        if args.max_window is not None and length > args.max_window:
            continue
        if (event['rturn'] * 4 + 2) >= frame_counts[event['clip']]:
            continue
        events.append(event)
        if args.limit and len(events) >= args.limit:
            break
    print(f'{len(events)} clean events to score; {len(completed)} already completed', flush=True)
    if not events:
        return
    model = H.load(args.model, args.device)
    print('MoP scorer loaded', flush=True)
    start = time.monotonic()
    with args.out.open('a') as output:
        for index, event in enumerate(events, 1):
            scored = score_event(event, model, args, frame_counts[event['clip']])
            output.write(json.dumps(scored) + '\n')
            output.flush()
            counts = {choice: sum(row['argmax'] == choice for row in scored['window'])
                      for choice in CHOICES}
            print(f'{index}/{len(events)} source_index={event["source_index"]} id={event["id"]} '
                  f'{len(scored["window"])} turns choices={counts} '
                  f'elapsed={time.monotonic() - start:.0f}s', flush=True)


if __name__ == '__main__':
    main()
