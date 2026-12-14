"""Run a standing question over aligned RGB, depth and foveated-gaze videos."""
import argparse
from collections import deque
from contextlib import ExitStack, closing, redirect_stdout
import json
import sys
from pathlib import Path

from modality_selection.choices import CHOICES, MODALITY_INDEX, TEXT_CHOICES, canonical_text, modalities_for


def observe(checkpoint, paths, question, *, model="blip-live-mod", fixed="rgb",
            seconds=None, seed=42, device="cuda:0"):
    """Yield one decision per second. A modality action applies to the next observation."""
    from .engine import SYSTEM, StreamingSession, StreamEngine
    from .media import TimestampReader, resized
    from modality_selection.eval_policy import (
        MOD_VALUE, history_with_modality, install_modality_constraint, publish_mop_routing,
    )
    import torch

    if model not in ("blip-live-mod", "promm", "videochat3"):
        raise ValueError(f"Unknown model: {model}")
    dynamic = model == "blip-live-mod"
    if not question.strip() or (seconds is not None and seconds < 1):
        raise ValueError("Supply a question and a positive duration")
    if dynamic and fixed != "rgb":
        raise ValueError("BLIP-Live-MoD starts with RGB and selects subsequent inputs")
    if model == "videochat3" and fixed != "rgb":
        raise ValueError("The pretrained control in this demo expects RGB")
    legal = [choice.text for choice in CHOICES if set(choice.modalities) <= paths.keys()]
    fed = "rgb" if dynamic else canonical_text(fixed)
    if fed not in legal:
        raise ValueError(f"No aligned stream supplied for initial input {fed!r}")

    with ExitStack() as stack:
        readers = {name: stack.enter_context(closing(TimestampReader(path))) for name, path in paths.items()}
        if len({(r.fps, r.count) for r in readers.values()}) != 1:
            raise ValueError("Input videos must share a frame rate and frame count")
        source = next(iter(readers.values()))
        rounds = int(source.count / source.fps)
        if rounds < 1:
            raise ValueError("Supply at least one full second of video")
        torch.manual_seed(seed)
        engine = StreamEngine(
            str(checkpoint), device=device, min_pixels=784, max_pixels=100352,
            attn_implementation="sdpa" if device == "cpu" else "flash_attention_2",
        )
        if bool(getattr(engine.model.config, "mop_enabled", False)) != (model != "videochat3"):
            raise ValueError("Checkpoint probe configuration disagrees with the chosen model")
        if dynamic:
            install_modality_constraint(engine.model, engine.processor.tokenizer, legal)
        session = StreamingSession(engine, system=SYSTEM, question=question, question_time=0,
                                   max_rounds=32, global_question=True, max_tokens=96,
                                   temperature=.7, top_p=1., top_k=20)
        history = deque(maxlen=32)
        for second in range(min(seconds or rounds, rounds)):
            names = modalities_for(fed)
            frames = [resized(readers[name].read(second + .5), 100352) for name in names]
            history.append([MODALITY_INDEX[name] for name in names])
            if model != "videochat3":
                publish_mop_routing(engine.model, engine.processor,
                                    [len(turn) for turn in history],
                                    [index for turn in history for index in turn])
            raw = session.step(frames, round_idx=second, frame_max_pixels=100352)
            requested = fed
            if dynamic:
                match = MOD_VALUE.search(raw)
                requested = canonical_text(match.group(1)) if match else "rgb"
                if requested not in legal:
                    raise ValueError(f"Model requested an unavailable stream: {requested}")
                session._last_answer = history_with_modality(raw, requested)
            yield {"time": second + .5, "observed": fed, "response": raw, "next": requested}
            fed = requested


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Local HF export with model and processor code")
    parser.add_argument("--question", required=True)
    for name in ("rgb", "depth", "gaze"):
        parser.add_argument("--" + name, type=Path, help=f"Aligned {name} video")
    parser.add_argument("--model", choices=["blip-live-mod", "promm", "videochat3"], default="blip-live-mod")
    parser.add_argument("--fixed", choices=TEXT_CHOICES, default="rgb", help="Input subset for fixed ProMM inference")
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in ("rgb", "depth", "gaze") if getattr(args, name)}
    # Custom checkpoint code and Transformers may print diagnostics while loading.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        for row in observe(args.checkpoint, paths, args.question, model=args.model, fixed=args.fixed,
                           seconds=args.seconds, seed=args.seed, device=args.device):
            print(json.dumps(row, ensure_ascii=False), file=output, flush=True)
