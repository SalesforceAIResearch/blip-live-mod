"""Prepare multi-view VisCoP captions with the original per-record modality sampling."""
import argparse
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

from decord import VideoReader

from training.data.output import new_jsonl


CANON = ["rgb", "depth", "gaze"]
VIDEO_CONTEXT = "<VIDEO_CONTEXT>"
PROBE_CONTEXT = "<PROBE_CONTEXT>"


def instruction_from(content):
    if isinstance(content, list):
        content = " ".join(c.get("text", "") for c in content if c.get("type") == "text")
    # strip leading <video> markers
    return content.replace("<video>", "").strip()


@lru_cache(maxsize=8)
def probe_meta(media_root, rel_path):
    vr = VideoReader(os.path.join(media_root, rel_path), num_threads=1)
    n = len(vr)
    fps = float(vr.get_avg_fps())
    hw = vr[0].asnumpy().shape
    return n, fps, int(hw[1]), int(hw[0])  # width, height


def build_record(idx, rec, keep_depth, keep_gaze):
    videos = rec["videos"]
    by_mod = {"rgb": videos[0], "depth": videos[1], "gaze": videos[2]}
    selected = ["rgb"] + (["depth"] if keep_depth else []) + (["gaze"] if keep_gaze else [])
    # metadata from rgb (shared by derived streams)
    try:
        n, fps, w, h = probe_meta(os.environ["BLIP_VISCOP_MEDIA"], by_mod["rgb"])
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Could not read VisCoP media {by_mod['rgb']}") from exc
    if n <= 0 or fps <= 0:
        raise ValueError(f"Empty video or invalid frame rate: {by_mod['rgb']}")
    duration = n / fps
    content = []
    modality_ids = []
    for m in selected:
        content.append({
            "type": "video_url",
            "video_url": {"url": by_mod[m]},
            "video_metadata": {
                "total_num_frames": int(n), "fps": float(fps), "duration": float(duration),
                "width": int(w), "height": int(h), "video_backend": "decord",
            },
        })
        modality_ids.append(CANON.index(m))
    instr = instruction_from(rec["messages"][0]["content"])
    text = (VIDEO_CONTEXT * len(selected)) + PROBE_CONTEXT + "\n" + instr
    content.append({"type": "text", "text": text})
    assistant = rec["messages"][1]["content"]
    return {
        "id": idx,
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": assistant},
        ],
        "mop_modality_ids": modality_ids,
        "mop_example_ids": [0] * len(modality_ids),
    }


def _worker(args):
    idx, line, keep_p = args
    rec = json.loads(line)
    rng = random.Random(idx)
    keep_depth = rng.random() < keep_p
    keep_gaze = rng.random() < keep_p
    return build_record(idx, rec, keep_depth, keep_gaze)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--media-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--keep_p", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    if args.workers < 1 or args.limit < 0 or not 0 <= args.keep_p <= 1:
        ap.error("Invalid worker count, limit or modality retention probability")
    os.environ["BLIP_VISCOP_MEDIA"] = args.media_root

    lines = open(args.src).read().splitlines()
    if args.limit > 0:
        lines = lines[: args.limit]
    tasks = [(i, ln, args.keep_p) for i, ln in enumerate(lines)]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_ok = 0
    counts = {1: 0, 2: 0, 3: 0}
    with new_jsonl(args.out) as f, ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(_worker, tasks, chunksize=16):
            f.write(json.dumps(rec) + "\n")
            n_ok += 1
            counts[len(rec["mop_modality_ids"])] += 1
    print(f"wrote {n_ok}/{len(tasks)} -> {args.out}")
    print(f"modality-count distribution: 1-mod(rgb only)={counts[1]}, 2-mod={counts[2]}, 3-mod={counts[3]}")


if __name__ == "__main__":
    main()
