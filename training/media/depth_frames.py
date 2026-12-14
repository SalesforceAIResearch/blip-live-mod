"""Distributed RGB-frame -> depth-frame conversion with Depth Anything V2.

Depth Anything V2 produces one grayscale JPEG for each numbered RGB frame.
The output mirrors the input tree and preserves the source resolution by default.
"""

import argparse
import glob
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torchvision.transforms import Compose
from tqdm import tqdm

from depth_anything_v2.dpt import DepthAnythingV2
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

from directories import check_media_roots


MODEL_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def get_dist_info():
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    return rank, local_rank, world_size


def find_frame_dirs(input_dir):
    """Return sorted list of dirs (relative to input_dir) that contain >=1 .jpg."""
    rel = []
    for root, _, files in os.walk(input_dir):
        if any(f.endswith('.jpg') for f in files):
            rel.append(os.path.relpath(root, input_dir))
    return sorted(rel)


def build_model(args, device):
    model = DepthAnythingV2(**MODEL_CONFIGS[args.encoder])
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def make_transform(input_size):
    """Exactly DepthAnythingV2.image2tensor's transform (minus the device move)."""
    return Compose([
        Resize(width=input_size, height=input_size, resize_target=False,
               keep_aspect_ratio=True, ensure_multiple_of=14,
               resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])


def decode_preprocess(fp, transform):
    """Read one JPEG -> (name, CPU float tensor (3,H',W'), (h,w))."""
    img = cv2.imread(fp)                                    # BGR uint8
    if img is None:
        raise ValueError(f"Could not read {fp}")
    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255.0
    t = transform({'image': rgb})['image']                 # CHW float32 np
    return (os.path.basename(fp), torch.from_numpy(t), (h, w))


def prepare_dir(frames, transform, io_threads):
    """Parallel decode+preprocess all frames of a dir (CPU) -> list of items."""
    if not frames:
        return []
    with ThreadPoolExecutor(max_workers=io_threads) as ex:
        items = list(ex.map(lambda fp: decode_preprocess(fp, transform), frames))
    return [it for it in items if it is not None]


@torch.no_grad()
def process_prepared(model, items, tmp_dir, args, cmap, device, writer_ex):
    """Batched GPU inference over pre-decoded items; writes JPEGs via writer_ex."""
    groups = defaultdict(list)
    for it in items:                                       # group by resolution (usually 1)
        groups[it[2]].append(it)
    futs = []
    for hw, grp in groups.items():
        for b in range(0, len(grp), args.batch_size):
            chunk = grp[b:b + args.batch_size]
            batch = torch.stack([it[1] for it in chunk], 0).to(device, non_blocking=True)
            depth = model.forward(batch)                   # (B, H', W')
            depth = F.interpolate(depth[:, None], hw, mode='bilinear', align_corners=True)[:, 0]
            depth = depth.float().cpu().numpy()
            for (name, _, _), dep in zip(chunk, depth):
                vis = maybe_downscale(to_depth_jpg(dep, args.grayscale, cmap), args.max_side)
                futs.append(writer_ex.submit(
                    safe_imwrite, os.path.join(tmp_dir, name), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality]))
    for f in futs:
        f.result()   # re-raises any write failure -> dir not published, job fails loudly


def maybe_downscale(img, max_side):
    if not max_side:
        return img
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    s = max_side / float(max(h, w))
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)


def safe_imwrite(path, img, params):
    """cv2.imwrite that RAISES on failure (e.g. disk full) instead of silently
    returning False, so a full filesystem can never masquerade as success."""
    if not cv2.imwrite(path, img, params):
        raise RuntimeError(f'cv2.imwrite failed (disk full / unwritable?): {path}')
    return True


def to_depth_jpg(depth_2d, grayscale, cmap):
    """Per-frame min-max normalize a single depth map -> uint8 BGR image for imwrite."""
    d_min, d_max = depth_2d.min(), depth_2d.max()
    if d_max - d_min > 1e-8:
        d = (depth_2d - d_min) / (d_max - d_min) * 255.0
    else:
        d = np.zeros_like(depth_2d)
    d = d.astype(np.uint8)
    if grayscale:
        return np.repeat(d[..., np.newaxis], 3, axis=-1)                      # 3-ch gray
    return (cmap(d)[:, :, :3] * 255)[:, :, ::-1].astype(np.uint8)             # BGR color


def parse_args():
    p = argparse.ArgumentParser(description='Distributed RGB-frame->depth-frame conversion (Depth Anything V2).')
    p.add_argument('input_dir', type=str, help='Root of RGB frame dirs (searched recursively).')
    p.add_argument('output_dir', type=str, help='Root to write depth frames (structure mirrored).')
    p.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    p.add_argument('--checkpoint', type=str, required=True, help='Depth Anything V2 checkpoint')
    p.add_argument('--input-size', type=int, default=518, help='Inference resolution (÷14).')
    p.add_argument('--max-side', type=int, default=0, help='Downscale depth output long side to this (0=off).')
    p.add_argument('--batch-size', type=int, default=32, help='Frames per forward pass.')
    p.add_argument('--io-threads', type=int, default=8,
                   help='Threads per rank for JPEG decode/preprocess and writing.')
    p.add_argument('--jpeg-quality', type=int, default=95)
    p.add_argument('--color', dest='grayscale', action='store_false',
                   help='Save Spectral colormap instead of grayscale (default: grayscale).')
    p.set_defaults(grayscale=True)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--limit', type=int, default=None, help='Only first N dirs (across all ranks).')
    clips = p.add_mutually_exclusive_group()
    clips.add_argument('--include', help='File of relative clip IDs, one per line')
    clips.add_argument('--exclude', help='File of relative clip IDs to omit')
    args = p.parse_args()
    check_media_roots(args.input_dir, args.output_dir)
    return args


def main():
    args = parse_args()
    rank, local_rank, world_size = get_dist_info()
    use_dist = world_size > 1
    if use_dist:
        dist.init_process_group(backend='gloo', timeout=timedelta(hours=48))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f'cuda:{local_rank}'
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f'Checkpoint not found: {args.checkpoint}')

    cmap = None
    if not args.grayscale:
        import matplotlib
        cmap = matplotlib.colormaps.get_cmap('Spectral_r')

    if rank == 0:
        print(f'[rank 0] world_size={world_size} encoder={args.encoder} '
              f'input_size={args.input_size} batch_size={args.batch_size} '
              f'grayscale={args.grayscale} device={device}', flush=True)
        print(f'[rank 0] checkpoint={args.checkpoint}', flush=True)

    model = build_model(args, device)

    def out_for(rel):
        return os.path.join(args.output_dir, rel)

    all_rel = find_frame_dirs(args.input_dir)
    if args.include or args.exclude:
        with open(args.include or args.exclude) as source:
            selected = set(source.read().splitlines())
        if args.include and selected.difference(all_rel):
            raise FileNotFoundError('Missing RGB directories in the requested clip list')
        all_rel = [rel for rel in all_rel if (rel in selected) == bool(args.include)]
    if args.limit is not None:
        all_rel = all_rel[:args.limit]

    def done(rel):
        o = out_for(rel)
        if not os.path.isdir(o):
            return False
        n_in = len(glob.glob(os.path.join(args.input_dir, rel, '*.jpg')))
        n_out = len(glob.glob(os.path.join(o, '*.jpg')))
        return n_out == n_in and n_in > 0

    assigned = all_rel[rank::world_size]
    my_rel = assigned if args.overwrite else [rel for rel in assigned if not done(rel)]
    print(f"[rank {rank}] {len(my_rel)} remaining of {len(assigned)} assigned clips", flush=True)

    # Pipeline: a background thread decode+preprocesses the NEXT dir (parallelized
    # across io-threads) while the GPU processes the current dir, and a writer pool
    # saves JPEGs, so the GPU rarely stalls on JPEG decode / preprocess / write.
    transform = make_transform(args.input_size)
    prefetch_ex = ThreadPoolExecutor(max_workers=1)
    writer_ex = ThreadPoolExecutor(max_workers=args.io_threads)

    def submit_prep(rel):
        frames = sorted(glob.glob(os.path.join(args.input_dir, rel, '*.jpg')))
        return prefetch_ex.submit(prepare_dir, frames, transform, args.io_threads)

    processed = 0
    next_fut = submit_prep(my_rel[0]) if my_rel else None
    pbar = tqdm(total=len(my_rel), position=rank, desc=f'[gpu {rank}]', dynamic_ncols=True)
    for i, rel in enumerate(my_rel):
        items = next_fut.result()
        if i + 1 < len(my_rel):
            next_fut = submit_prep(my_rel[i + 1])
        pbar.update(1)
        if not items:
            continue
        out_dir = out_for(rel)
        tmp_dir = out_dir + '.tmp'
        if os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir, exist_ok=True)
        process_prepared(model, items, tmp_dir, args, cmap, device, writer_ex)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.replace(tmp_dir, out_dir)
        processed += 1
    pbar.close()
    writer_ex.shutdown(wait=True)
    prefetch_ex.shutdown(wait=True)

    if use_dist:
        counts = torch.tensor([processed, len(my_rel)], dtype=torch.long)
        dist.reduce(counts, dst=0, op=dist.ReduceOp.SUM)
        dist.barrier()
        if rank == 0:
            p, t = counts.tolist()
            print(f'\n[rank 0] All ranks done. processed_dirs={p}, total_dirs={t}', flush=True)
        dist.destroy_process_group()
    else:
        print(f'\nDone. processed_dirs={processed}, total_dirs={len(my_rel)}', flush=True)


if __name__ == '__main__':
    main()
