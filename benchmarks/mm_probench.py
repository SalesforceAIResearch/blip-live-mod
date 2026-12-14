"""Run the MM-ProBench exact-window, multiple-alert timing protocol on one GPU."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from .mm_probench_protocol import observation_seconds
from modality_selection.choices import TEXT_CHOICES


def run_episode(model, video, question, posed_sec, media):
    duration = model.open(media, video)
    seconds = observation_seconds(posed_sec, duration)
    if not seconds:
        raise ValueError(f"No observable frames after the query in {video}")
    first = seconds[0]
    model.reset(question, first)
    prefix = max(0, first - model.max_rounds + 1)
    for second in range(prefix, first):
        model.observe(second, active=False)
    return dict(turns=[model.observe(s, active=True) for s in seconds],
                prefix_start=prefix, duration=duration, termination="horizon")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--media", type=Path, required=True, help="Parent of rgb_videos, depth_videos, foveated_videos")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", choices=("blip-live-mod", "promm", "videochat3"), default="blip-live-mod")
    parser.add_argument("--fixed", choices=TEXT_CHOICES)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.limit is not None and args.limit < 1:
        parser.error("Invalid shard or sample limit")
    if args.fixed and args.model == "blip-live-mod":
        parser.error("--fixed requires --model promm or videochat3")
    from .mm_probench_model import BenchmarkModel
    kinds = {"blip-live-mod": "selector", "promm": "mop", "videochat3": "base"}
    kind = kinds[args.model]
    entries = [json.loads(line) for line in args.annotation.read_text().splitlines() if line.strip()]
    if len({s["sample_id"] for s in entries}) != len(entries):
        raise ValueError("Duplicate annotation sample IDs")
    selected = entries[args.shard::args.shards][:args.limit]
    if not selected:
        parser.error("Empty shard")
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / f"predictions_{args.shard:02d}.jsonl"
    if target.exists():
        raise FileExistsError(target)
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    model = BenchmarkModel(str(args.checkpoint), kind, args.fixed or "rgb")
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output, delete=False) as stream:
            artifact = Path(stream.name)
            for sample in selected:
                query = sample["query"]
                episode = run_episode(model, sample["video"], query["text"], query["posed_sec"], args.media)
                row = dict(sample_id=sample["sample_id"], kind=kind, model_name=args.model, **episode)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(sample["sample_id"], len(row["turns"]), "observations", flush=True)
            os.fsync(stream.fileno())
        os.link(artifact, target)
        artifact.unlink()
    finally:
        model.close()


if __name__ == "__main__":
    main()
