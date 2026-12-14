"""Download the training sources and unpack only the clips in sources/*.tsv."""
import csv
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

from prepare_annotations import inventory


OL617K = ("MCG-NJU/VideoChat3-OL617k", "5392a740ea0607349de04556b5d95f32cef3a370")
VISCOP = ("dreilly/ViSCoP_data", "bcefc069124273a561e489db6f6d610a9acedac3")
LLAVA = ("lmms-lab/LLaVA-Video-178K", "6d8c562dc26d70042a0d9704d1cae58c94b89098")
VISCOP_JSON = "train-instr_viscop_egoview.json"


def fetch(dataset, filename, dest):
    from huggingface_hub import hf_hub_download

    if not (dest / filename).is_file():
        hf_hub_download(dataset[0], filename, revision=dataset[1], repo_type="dataset", local_dir=dest)
    return dest / filename


def save(stream, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".partial")
    with stream, temp.open("wb") as out:
        shutil.copyfileobj(stream, out)
    temp.replace(target)


def missing(root, paths):
    return {name for name in paths if not (root / name).is_file() or not (root / name).stat().st_size}


def ego4d(dest, manifest):
    clips = {r["clip"].rsplit("_", 2)[0] + ".mp4" for r in inventory("ego")}
    needed = missing(dest, clips)
    if not needed:
        return
    if not manifest or not manifest.is_file():
        raise SystemExit("Set EGO4D_MANIFEST to the Ego4D v2 clips/manifest.csv file.")
    with manifest.open() as f:
        urls = {r["exported_clip_uid"] + ".mp4": r["s3_path"] for r in csv.DictReader(f)}
    if needed - urls.keys():
        raise SystemExit(f"{manifest} is missing {len(needed - urls.keys())} Ego4D clips.")
    dest.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(sorted(needed), 1):
        print(f"Ego4D {i}/{len(needed)}  {name}", flush=True)
        temp = (dest / name).with_suffix(".partial")
        subprocess.run(["aws", "s3", "cp", urls[name], temp, "--only-show-errors"], check=True)
        temp.replace(dest / name)


def llava(src):
    from huggingface_hub import list_repo_files

    needed = missing(src / "llava", {r["clip"] + ".mp4" for r in inventory("exo")})
    if not needed:
        return
    archives = list_repo_files(LLAVA[0], revision=LLAVA[1], repo_type="dataset")
    for name in sorted(archives):
        subset = name.split("/")[0]
        if not Path(name).match("*_videos_*.tar.gz") or not any(c.startswith(subset + "/") for c in needed):
            continue
        print(f"Extracting selected videos from {name}", flush=True)
        path = fetch(LLAVA, name, src / "llava_archives")
        with tarfile.open(path, "r|gz") as tar:
            for member in tar:
                clip = str(Path(subset) / member.name)
                if member.isfile() and clip in needed:
                    save(tar.extractfile(member), src / "llava" / clip)
                    needed.remove(clip)
    if needed:
        raise SystemExit(f"Missing {len(needed)} LLaVA clips, including {min(needed)}")


def viscop(dest):
    needed = missing(dest / "egocentric_videos", {r["clip"] for r in inventory("viscop")})
    if needed:
        path = fetch(VISCOP, "egocentric_videos.zip", dest)
        with zipfile.ZipFile(path) as archive:
            for name in sorted(needed):
                save(archive.open(f"egocentric_videos/{name}"), dest / "egocentric_videos" / name)


def download(src):
    shards = {row["annotation"] for name in ("ego", "exo") for row in inventory(name)}
    for name in sorted(shards):
        fetch(OL617K, name, src / "ol617k")
    fetch(VISCOP, VISCOP_JSON, src / "viscop")
    viscop(src / "viscop")
    llava(src)
