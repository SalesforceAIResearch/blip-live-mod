"""Convert the 4-fps LLaVA-Exo RGB frame directories to aligned depth MP4s.

Each output contains exactly the available source JPEGs, in numbered order, at
4 fps. Depth Anything V2 vitl produces per-frame min/max-normalized 8-bit
grayscale replicated to three channels, matching the existing depth-JPEG
training convention. MP4V writes to a temporary file; only a verified video is
atomically published. A final manifest records actual frame counts, which are
not the same as the current annotation's total_num_frames values.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchvision.transforms import Compose

from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

from directories import check_media_roots


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}

# The depth head upsamples a (batch, features // 2, height, width) tensor.
# PyTorch's NHWC bilinear kernel rejects tensors with >= INT_MAX elements;
# keep a generous margin below that limit for wide/panoramic source frames.
MAX_HEAD_INTERPOLATION_ELEMENTS = 1_000_000_000


def inference_batch_size(shape: tuple[int, ...], requested: int, encoder: str) -> int:
    height, width = shape[-2:]
    elements_per_frame = (MODEL_CONFIGS[encoder]['features'] // 2) * height * width
    safe = MAX_HEAD_INTERPOLATION_ELEMENTS // elements_per_frame
    if safe < 1:
        raise RuntimeError(
            f'{height}x{width} preprocessed frame exceeds the depth-head interpolation limit'
        )
    return min(requested, safe)


def build_model(args: argparse.Namespace, device: str) -> DepthAnythingV2:
    model = DepthAnythingV2(**MODEL_CONFIGS[args.encoder])
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
    return model.to(device).eval()


def make_transform(input_size: int) -> Compose:
    return Compose([
        Resize(width=input_size, height=input_size, resize_target=False,
               keep_aspect_ratio=True, ensure_multiple_of=14,
               resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])


def decode_preprocess(path: str, transform: Compose) -> tuple | None:
    frame = cv2.imread(path)
    if frame is None:
        return None
    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) / 255.0
    tensor = transform({'image': rgb})['image']
    return Path(path).name, torch.from_numpy(tensor), (height, width)


def to_depth_bgr(depth: np.ndarray) -> np.ndarray:
    low, high = float(depth.min()), float(depth.max())
    if high - low > 1e-8:
        grayscale = ((depth - low) / (high - low) * 255.0).astype(np.uint8)
    else:
        grayscale = np.zeros_like(depth, dtype=np.uint8)
    return np.repeat(grayscale[..., None], 3, axis=-1)


def annotation_entries(annotation: Path) -> list[dict]:
    entries: dict[str, dict] = {}
    with annotation.open() as handle:
        for line_number, line in enumerate(handle, 1):
            sample = json.loads(line)
            for message in sample['messages']:
                content = message.get('content')
                if not isinstance(content, list):
                    continue
                video = next((item for item in content if item.get('type') == 'video_url'), None)
                if video is None:
                    continue
                rel = video['video_url']['url']
                path = Path(rel)
                if path.is_absolute() or '..' in path.parts or path.suffix:
                    raise ValueError(f'unsafe/non-directory video URL on line {line_number}: {rel}')
                meta = video.get('video_metadata', {})
                if meta.get('fps') != 4:
                    raise ValueError(f'{rel}: expected 4-fps source frames, got {meta.get("fps")}')
                entry = {'url': rel, 'annotated_frames': int(meta['total_num_frames'])}
                if rel in entries and entries[rel] != entry:
                    raise ValueError(f'{rel}: inconsistent annotation metadata')
                entries[rel] = entry
                break
    if not entries:
        raise ValueError(f'no video URLs in {annotation}')
    return [entries[key] for key in sorted(entries)]


def frame_paths(frame_dir: Path) -> list[Path]:
    if not frame_dir.is_dir():
        raise FileNotFoundError(frame_dir)
    paths = sorted(path for path in frame_dir.iterdir() if path.suffix.lower() == '.jpg')
    if not paths or paths[0].name != '00000001.jpg' or paths[-1].name != f'{len(paths):08d}.jpg':
        raise ValueError(f'missing/nonsequential JPEGs in {frame_dir}')
    return paths


def video_info(path: Path, expected_frames: int) -> dict | None:
    if not path.is_file() or path.stat().st_size < 1024:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if count != expected_frames or abs(fps - 4.0) > 0.01 or width <= 0 or height <= 0:
            return None
        first_ok, _ = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, expected_frames - 1)
        last_ok, _ = cap.read()
        if not first_ok or not last_ok:
            return None
        return {'frames': count, 'fps': fps, 'width': width, 'height': height,
                'bytes': path.stat().st_size}
    finally:
        cap.release()


def out_path(output_root: Path, entry: dict) -> Path:
    return output_root / f'{entry["url"]}.mp4'


def available_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024 ** 3)


@torch.no_grad()
def convert_one(model, transform, input_root: Path, output_root: Path, entry: dict,
                args: argparse.Namespace, rank: int) -> None:
    frames = frame_paths(input_root / entry['url'])
    if len(frames) != entry['source_frames']:
        raise RuntimeError(f'{entry["url"]}: source frame count changed during the run')
    target = out_path(output_root, entry)
    target.parent.mkdir(parents=True, exist_ok=True)
    if available_gib(output_root) < args.min_free_gib:
        raise RuntimeError(f'less than {args.min_free_gib} GiB free; stopping before disk fills')
    temp = target.with_name(f'{target.stem}.partial.{os.environ.get("SLURM_JOB_ID", "local")}'
                            f'.{rank}.{os.getpid()}.mp4')
    writer = None
    source_hw = None
    written = 0
    try:
        with ThreadPoolExecutor(max_workers=args.io_threads) as pool:
            for start in range(0, len(frames), args.batch_size):
                items = list(pool.map(lambda path: decode_preprocess(str(path), transform),
                                      frames[start:start + args.batch_size]))
                if any(item is None for item in items):
                    raise RuntimeError(f'{entry["url"]}: unreadable JPEG in batch {start}')
                shapes = {(tuple(item[1].shape), item[2]) for item in items}
                if len(shapes) != 1:
                    raise RuntimeError(f'{entry["url"]}: mixed frame dimensions in batch {start}')
                height, width = items[0][2]
                if writer is None:
                    source_hw = (height, width)
                    writer = cv2.VideoWriter(str(temp), cv2.VideoWriter_fourcc(*'mp4v'), 4.0,
                                             (width + width % 2, height + height % 2))
                    if not writer.isOpened():
                        raise RuntimeError(f'could not open MP4 writer: {temp}')
                elif (height, width) != source_hw:
                    raise RuntimeError(f'{entry["url"]}: frame dimensions changed between batches')
                microbatch = inference_batch_size(items[0][1].shape, args.batch_size,
                                                  args.encoder)
                for offset in range(0, len(items), microbatch):
                    batch = torch.stack([item[1] for item in items[offset:offset + microbatch]]).to(args.device)
                    depth = model.forward(batch)
                    depth = F.interpolate(depth[:, None], (height, width),
                                          mode='bilinear', align_corners=True)[:, 0]
                    for depth_map in depth.float().cpu().numpy():
                        frame = to_depth_bgr(depth_map)
                        if width % 2 or height % 2:
                            frame = cv2.copyMakeBorder(frame, 0, height % 2, 0, width % 2,
                                                       cv2.BORDER_REPLICATE)
                        writer.write(frame)
                        written += 1
                    del batch, depth
        writer.release()
        writer = None
        if written != len(frames) or video_info(temp, len(frames)) is None:
            raise RuntimeError(f'{entry["url"]}: MP4 verification failed ({written}/{len(frames)})')
        os.replace(temp, target)
    finally:
        if writer is not None:
            writer.release()
        if temp.exists():
            temp.unlink()


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(output_root: Path, entries: list[dict], args: argparse.Namespace) -> None:
    clips = []
    for entry in entries:
        target = out_path(output_root, entry)
        info = video_info(target, entry['source_frames'])
        if info is None:
            raise RuntimeError(f'incomplete output at final audit: {target}')
        clips.append({**entry, 'depth_video': f'{entry["url"]}.mp4', **info})
    manifest = {
        'schema_version': 1,
        'source_annotation': str(args.annotation),
        'source_frame_root': str(args.input_root),
        'depth_video_root': str(output_root),
        'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': checkpoint_sha256(args.checkpoint),
        'encoder': args.encoder,
        'input_size': args.input_size,
        'codec': 'mp4v',
        'fps': 4,
        'depth_encoding': 'per-frame minmax uint8 grayscale replicated to three channels',
        'padding': 'replicate final column/row to even dimensions; source metadata retains original size',
        'clips': clips,
    }
    temp = output_root / 'manifest.json.partial'
    with temp.open('w') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    os.replace(temp, output_root / 'manifest.json')
    print(f'[rank 0] verified {len(clips)} depth MP4s; manifest={output_root / "manifest.json"}',
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_root', type=Path, help='4-fps RGB JPEG frame root')
    parser.add_argument('output_root', type=Path, help='mirrored depth MP4 root')
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--encoder', default='vitl', choices=('vits', 'vitb', 'vitl', 'vitg'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--io-threads', type=int, default=8)
    parser.add_argument('--min-free-gib', type=float, default=80)
    parser.add_argument('--limit', type=int, help='first N annotation videos for a pilot')
    parser.add_argument('--url', help='one exact annotation video URL for a pilot')
    args = parser.parse_args()
    check_media_roots(args.input_root, args.output_root)
    args.input_root = args.input_root.resolve()
    args.output_root = args.output_root.resolve()
    args.annotation = args.annotation.resolve()
    if args.checkpoint is None:
        args.checkpoint = Path(__file__).resolve().parent / 'checkpoints' / f'depth_anything_v2_{args.encoder}.pth'
    args.checkpoint = args.checkpoint.resolve()
    if not args.input_root.is_dir() or not args.annotation.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError('input root, annotation, and checkpoint must exist')
    if args.batch_size <= 0 or args.io_threads <= 0 or args.min_free_gib < 0:
        raise ValueError('batch size and I/O threads must be positive; free-space threshold cannot be negative')
    if args.limit is not None and args.limit <= 0:
        raise ValueError('--limit must be positive')
    if args.limit is not None and args.url is not None:
        raise ValueError('--limit and --url are mutually exclusive')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for depth extraction')

    rank = int(os.environ.get('RANK', '0'))
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    torch.cuda.set_device(local_rank)
    args.device = f'cuda:{local_rank}'
    if world_size > 1:
        dist.init_process_group('gloo', timeout=timedelta(hours=72))
    payload = [None]
    if rank == 0:
        args.output_root.mkdir(parents=True, exist_ok=True)
        entries = annotation_entries(args.annotation)
        if args.url is not None:
            entries = [entry for entry in entries if entry['url'] == args.url]
            if not entries:
                raise ValueError(f'URL not found in annotation: {args.url}')
        if args.limit is not None:
            entries = entries[:args.limit]
        mismatched = 0
        for entry in entries:
            entry['source_frames'] = len(frame_paths(args.input_root / entry['url']))
            mismatched += entry['source_frames'] != entry['annotated_frames']
        pending = [entry for entry in entries
                   if video_info(out_path(args.output_root, entry), entry['source_frames']) is None]
        bins = [[] for _ in range(world_size)]
        load = [0] * world_size
        for entry in sorted(pending, key=lambda item: item['source_frames'], reverse=True):
            slot = min(range(world_size), key=lambda i: load[i])
            bins[slot].append(entry)
            load[slot] += entry['source_frames']
        payload[0] = (entries, bins)
        print(f'[rank 0] {len(entries)} clips, {sum(e["source_frames"] for e in entries)} frames; '
              f'{mismatched} annotation/frame-count mismatches; {len(pending)} pending; '
              f'planned frames per rank={load}; free={available_gib(args.output_root):.1f} GiB', flush=True)
    if world_size > 1:
        dist.broadcast_object_list(payload, src=0)
    entries, bins = payload[0]
    if bins[rank]:
        model = build_model(args, args.device)
        transform = make_transform(args.input_size)
        for index, entry in enumerate(bins[rank], 1):
            convert_one(model, transform, args.input_root, args.output_root, entry, args, rank)
            if index % 25 == 0 or index == len(bins[rank]):
                print(f'[rank {rank}] completed {index}/{len(bins[rank])} clips', flush=True)
    else:
        print(f'[rank {rank}] no pending clips; skipped model load', flush=True)
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        write_manifest(args.output_root, entries, args)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
