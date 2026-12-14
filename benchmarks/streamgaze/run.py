"""Evaluate both StreamGaze proactive tasks with the published readout prompts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("blip-live-mod", "promm", "videochat3"), default="blip-live-mod")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixed", choices=("rgb", "gaze", "rgb+gaze"))
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], help="Comma-separated device IDs")
    args = parser.parse_args()
    if args.model == "blip-live-mod" and args.fixed:
        parser.error("--fixed requires --model promm or videochat3")
    adapter = "SelectorReadout" if args.model == "blip-live-mod" else "FixedReadout"
    folder = Path(__file__).resolve().parent
    root = folder.parents[1]
    env = os.environ.copy()
    env.update(STREAMGAZE_MODEL_PATH=str(args.checkpoint.resolve()),
               STREAMGAZE_WARMUP_FRAMES="32", STREAMGAZE_POLICY_PREROLL_SECONDS="10",
               STREAMGAZE_READOUT_PROMPT_ID="recall", STREAMGAZE_READOUT_MAX_TOKENS="8",
               STREAMGAZE_FIXED_MODALITY=args.fixed or "rgb", STREAMGAZE_DECORD_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(root),env.get("PYTHONPATH","")]))
    env.pop("STREAMGAZE_READOUT_SYSTEM_PROMPT", None)
    env.update(STREAMGAZE_FPS="1.0", STREAMGAZE_MAX_ROUNDS="32", STREAMGAZE_MAX_TOKENS="128",
               STREAMGAZE_TEMPERATURE="0.7", STREAMGAZE_TOP_P="1.0", STREAMGAZE_TOP_K="20",
               STREAMGAZE_STANDBY_HIGH_RES_FRAMES="1", STREAMGAZE_TORCH_THREADS="3",
               TORCH_THREADS="3", OMP_NUM_THREADS="3", MKL_NUM_THREADS="3",
               OPENBLAS_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(args.checkpoint, trust_remote_code=True, local_files_only=True)
    for task in ("proactive_gaze_triggered_alert", "proactive_object_appearance_alert"):
        subprocess.run([sys.executable, str(folder / "run_sharded.py"), "--model_name", adapter,
                        "--data_file", str(args.data / "qa" / (task+".json")),
                        "--video_root", str(args.data / "videos/original_video"),
                        "--foveated_video_root", str(args.data / "videos/gaze_foveated_video"),
                        "--output_file", str(args.output / (task+"_output.json")),
                        "--work_dir", str(args.output / "checkpoints" / task),
                        "--trace_dir", str(args.output / "traces" / task), "--gpus", args.gpus],
                       env=env, check=True)


if __name__ == "__main__":
    main()
