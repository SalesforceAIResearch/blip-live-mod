"""Train ProMM or the modality selector on a single CUDA node."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def resolve_manifest(path):
    entries = json.loads(path.read_text())
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Training requires at least one named dataset")
    for entry in entries.values():
        for key in ("anno_path", "media_root"):
            value = (path.parent / entry[key]).resolve()
            if not (value.is_file() if key == "anno_path" else value.is_dir()):
                raise FileNotFoundError(value)
            entry[key] = str(value)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["promm", "selector"])
    parser.add_argument("--base", type=Path, required=True, help="MoP initialization from prepare_base.py")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New training run directory")
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--steps", type=int, help="Run a short training and export check")
    args = parser.parse_args()
    if args.gpus < 1 or 16 % args.gpus:
        parser.error("--gpus must divide the global batch size of 16")
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    base, output = args.base.resolve(), args.output.resolve()
    config = json.loads((base / "config.json").read_text())
    if not config.get("mop_enabled") or config.get("probe_token_id") != 151669:
        parser.error("--base must contain the MoP training initialization")
    training = Path(__file__).resolve().parent
    base_hashes = json.loads((training / "base-mop-hashes.json").read_text())
    index_name = "model.safetensors.index.json"
    if hashlib.sha256((base / index_name).read_bytes()).hexdigest() != base_hashes[index_name]["upstream"]:
        parser.error("--base must use the VideoChat3-4B initialization built by training/prepare_base.py")
    entries = resolve_manifest(args.manifest)
    root = training.parent
    vendor = root / "third_party" / "xtuner"
    output.mkdir(parents=True, exist_ok=False)
    manifest = output / "datasets.json"
    manifest.write_text(json.dumps(entries, indent=2) + "\n")
    recipe = dict(stage=args.stage, base=str(base), manifest=str(manifest), work_dir=str(output),
                  cache_dir=str(output / "dataset_cache"), steps=args.steps)
    launch = output / "recipe.json"
    launch.write_text(json.dumps(recipe, indent=2) + "\n")
    env = os.environ.copy()
    env.update(BLIP_TRAIN_CONFIG=str(launch), XTUNER_USE_FA3="0", TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=os.pathsep.join([str(vendor), str(root), env.get("PYTHONPATH", "")]))
    env.setdefault("MOP_PG_TIMEOUT_SEC", "1800")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Populate the HF custom-code cache before ranks start loading the processor concurrently.
    from transformers import AutoProcessor
    AutoProcessor.from_pretrained(base, trust_remote_code=True, local_files_only=True)
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                    f"--nproc-per-node={args.gpus}", "-m", "xtuner.v1.train.cli.sft",
                    "--config", str(training / "recipe.py")], env=env, check=True)


if __name__ == "__main__":
    main()
