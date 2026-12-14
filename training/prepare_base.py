"""Build the paper's MoP training initialization from a local VideoChat3-4B export."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_base(source, output):
    source, output = source.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    hashes = json.loads((HERE / "base-mop-hashes.json").read_text())
    for name, expected in hashes.items():
        if sha256(source / name) != expected["upstream"]:
            raise ValueError(f"{name} differs from the VideoChat3-4B source used for training")

    index = source / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values())
    if not shards or any(Path(s).name != s or not (source / s).is_file() for s in shards):
        raise ValueError("Missing or invalid weight shard in model.safetensors.index.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "base"
        stage.mkdir()
        for file in source.iterdir():
            if file.name in shards:
                (stage / file.name).symlink_to(os.path.relpath(file, output))
            elif file.is_file() and file.suffix in {".json", ".py", ".jinja", ".txt", ".md"}:
                if not file.name.startswith("demo"):
                    shutil.copyfile(file, stage / file.name)
        subprocess.run(["git", "apply", "--no-index", "--directory=base", str(HERE / "base-mop.patch")],
                       check=True, cwd=tmp)
        for name, expected in hashes.items():
            if "prepared" in expected and sha256(stage / name) != expected["prepared"]:
                raise ValueError(f"Prepared file differs from the training initialization: {name}")
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Unmodified local MCG-NJU/VideoChat3-4B")
    parser.add_argument("output", type=Path, help="New directory on the same machine")
    args = parser.parse_args()
    print(prepare_base(args.source, args.output))


if __name__ == "__main__":
    main()
