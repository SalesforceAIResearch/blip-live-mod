"""Generate and judge ProactiveVideoQA predictions or evaluate OVO-Timing."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import tempfile

from modality_selection.choices import TEXT_CHOICES, modalities_for

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "vlmevalkit"
sys.path[:0] = [str(VENDOR), str(VENDOR / "closedloop_eval")]


def dataset(args):
    # Isolate VLMEvalKit's annotation TSV and extracted-frame caches per run.
    cache = args.output / "cache" / str(args.shard)
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.update(LMUData=str(cache), PRED_FORMAT="tsv")
    if args.benchmark == "ovo-timing":
        from vlmeval.dataset.ovo_timing import OVOTiming
        os.environ["OVOBENCH_ROOT"] = str(args.data / "rgb_chunked_videos_4fps")
        os.environ["OVOBENCH_ONLINE_JSON"] = str(args.annotation or args.data / "anno_src/ovobench/ovobench_timing.json")
        return OVOTiming(fps=4, max_num_frames=128)
    from vlmeval.dataset.proactive_videoqa import ProactiveVideoQA
    os.environ["PROACTIVE_VIDEOQA_ROOT"] = str(args.data)
    return ProactiveVideoQA("ProactiveVideoQA_" + args.benchmark[5:].upper(), fps=1)


def load_model(args):
    from vlmeval.vlm.videochat3_proactivevqa.model import VideoChat3ProactiveVQA
    from model_closedloop import VideoChat3ProactiveVQAClosedLoop
    from model_rgbdepth_pvqa import VideoChat3RGBDepthPVQA
    from web_prompts import WEB_PROMPTS
    dynamic = args.model == "blip-live-mod"
    modalities = ["foveated" if m == "gaze" else m for m in modalities_for(args.fixed or "rgb")]
    kwargs = dict(model_path=str(args.checkpoint), temperature=.7, top_k=20, top_p=1. if dynamic else .8)
    if args.benchmark == "ovo-timing":
        from vlmeval.vlm.videochat3_ovotiming.model_rgbdepth import VideoChat3OVOTimingRGBDepth
        from vlmeval.vlm.videochat3_ovotiming.final_recipes import FINAL_RECIPES
        return VideoChat3OVOTimingRGBDepth(**kwargs, select_modalities=dynamic, modalities=modalities,
                   rgb_root=str(args.data / "rgb_chunked_videos_4fps"),
                   depth_root=str(args.data / "depth_chunked_videos_4fps"),
                   inference_recipes=FINAL_RECIPES if dynamic else None,
                   encode_frame_size=[224,224], encode_frame_size_standby=[448,448], standby_high_res_frames=3)
    web = args.benchmark == "pvqa-web"
    kwargs.update(max_rounds=32, max_tokens=128, target_fps=4. if web else 1.,
                  encode_frame_size=[128,784], encode_frame_size_standby=[512,784], standby_high_res_frames=3 if web else 1)
    if web:
        kwargs.update(pvqa_protocol="upstream-4fps", infer_fps=1., log_budget=False,
                      system_prompt=WEB_PROMPTS["joint_p16_evidence_modality"])
    if dynamic:
        return VideoChat3RGBDepthPVQA(**kwargs) if web else VideoChat3ProactiveVQAClosedLoop(**kwargs)
    return VideoChat3ProactiveVQA(modalities=modalities, **kwargs)


def generate(args, ds):
    import cv2
    import numpy as np
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    path = args.output / f"predictions_{args.shard:02d}.jsonl"
    if path.exists():
        raise FileExistsError(path)
    model = load_model(args)
    indices = list(range(args.shard, len(ds.data), args.shards))[:args.limit]
    if not indices:
        raise ValueError("Empty shard")
    with tempfile.NamedTemporaryFile(mode="w", delete=False, dir=args.output) as stream:
        for i in indices:
            row = ds.data.iloc[i]
            msg = ds.build_prompt(row)
            seed = None
            if args.benchmark == "pvqa-web":
                seed = 20261102 + int(row["index"])
            elif args.benchmark == "ovo-timing" and args.model == "blip-live-mod":
                seed = 20261014 + int(row["sample_id"])
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed % 2**32)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            prediction = model.generate(msg)
            output = dict(index=int(row["index"]), prediction=prediction)
            if args.benchmark == "ovo-timing":
                output["trace"] = model.last_trace
            elif args.model == "blip-live-mod":
                output["trace"] = dict(fed=model._picks, emitted=model._emitted, history_mod=model._hist)
            stream.write(json.dumps(output) + "\n")
            stream.flush()
            print(f"{args.benchmark} index {i}", flush=True)
    os.link(stream.name, path)
    Path(stream.name).unlink()


def merge(args, ds):
    import pandas as pd
    rows = []
    for path in sorted(args.output.glob("predictions_*.jsonl")):
        with path.open() as stream:
            rows.extend(json.loads(line) for line in stream)
    found = [row["index"] for row in rows]
    if len(found) != len(set(found)) or set(found) != set(ds.data["index"]):
        raise ValueError("Merge requires exactly one prediction per annotation")
    columns = ds.data if args.benchmark == "ovo-timing" else ds.data[["index", "question_id"]]
    result = columns.merge(pd.DataFrame(rows)[["index","prediction"]], on="index", validate="one_to_one")
    result.to_csv(args.output / "predictions.tsv", sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("pvqa-ego", "pvqa-web", "ovo-timing"))
    parser.add_argument("action", choices=("generate", "merge", "judge"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, help="Override OVO timing JSON")
    parser.add_argument("--model", choices=("blip-live-mod", "promm", "videochat3"), default="blip-live-mod")
    parser.add_argument("--fixed", choices=TEXT_CHOICES)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--judge-model", default="gpt-4.1")
    args = parser.parse_args()
    if args.action == "generate" and args.checkpoint is None:
        parser.error("Generation requires --checkpoint")
    if args.action == "judge" and args.benchmark == "ovo-timing":
        parser.error("OVO-Timing uses the offline timing scorer")
    if args.fixed and (args.model == "blip-live-mod" or args.benchmark != "pvqa-ego" and "gaze" in args.fixed):
        parser.error("Invalid fixed input for this model and benchmark")
    if not 0 <= args.shard < args.shards or args.limit is not None and args.limit <= 0:
        parser.error("Invalid shard or limit")
    ds = dataset(args)
    if args.action == "generate":
        generate(args, ds)
    elif args.action == "merge":
        merge(args, ds)
    else:
        ds.evaluate(str(args.output / "predictions.tsv"), model=args.judge_model)


if __name__ == "__main__":
    main()
