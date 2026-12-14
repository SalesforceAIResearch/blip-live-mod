"""Rebuild training inputs locally from the pinned upstream annotation releases."""
import argparse
import csv
import hashlib
import json
import tempfile
from collections import defaultdict
from pathlib import Path

# SHA-256 of the exact balanced inputs used by the two training stages.
EXPECTED = {
    "ego_timeqa": "c28094b0042b5e74d2d16d7b9ed1af482602c89f2480ada0caff8f93e7d9f8f8",
    "llava_exo_sample": "46ec9eaa6137c7683539ac35e63730bbead2f0761fc6454a830405e7e19a042a",
    "viscop_combined": "cbe63475834ce5f32a1a94c1761b1b35d6aee425c7c53f8e8a9ec1607c1c0199",
}
SOURCES = Path(__file__).resolve().parent / "sources"


def inventory(name):
    with (SOURCES / f"{name}.tsv").open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def proactive(name, root):
    """Scan each upstream shard once and emit the selected rows in training order."""
    rows = inventory(name)
    by_file = defaultdict(dict)
    for index, ref in enumerate(rows):
        by_file[ref["annotation"]][int(ref["line"])] = index

    with tempfile.TemporaryFile() as spool:
        offsets = [None] * len(rows)
        for filename, wanted in by_file.items():
            with (root / filename).open("rb") as source:
                for number, line in enumerate(source, 1):
                    if number not in wanted:
                        continue
                    index = wanted[number]
                    ref = rows[index]
                    row = json.loads(line)
                    if str(row["id"]) != ref["record_id"]:
                        raise ValueError(f"Unexpected record ID in {filename} line {number}")
                    videos = [item for msg in row["messages"] if isinstance(msg["content"], list)
                              for item in msg["content"] if item.get("type") == "video_url"]
                    if not videos or any(item["video_url"]["url"] != ref["clip"] for item in videos):
                        raise ValueError(f"Unexpected source clip in {filename} line {number}")
                    for video in videos:
                        video["video_metadata"].update(width=int(ref["width"]), height=int(ref["height"]))
                    offsets[index] = spool.tell()
                    spool.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        for index, offset in enumerate(offsets):
            if offset is None:
                raise ValueError(f"Missing {name} source record {rows[index]}")
            spool.seek(offset)
            yield spool.readline()


def viscop(path):
    with path.open("rb") as handle:
        raw = handle.read()
    if hashlib.sha256(raw).hexdigest() != "1497312767aa6205b60d5cd9055b31d8b17fba07ba4d951137365bbb2c736225":
        raise ValueError("Expected train-instr_viscop_egoview.json from the pinned ViSCoP release")
    upstream = json.loads(raw)
    for ref in inventory("viscop"):
        row = upstream[int(ref["row"]) - 1]
        if row["video"] != ref["clip"]:
            raise ValueError(f"Unexpected ViSCoP clip at row {ref['row']}")
        question, answer = row["conversations"]
        converted = {
            "messages": [
                {"role": "user", "content": "<video>\n" * 3 + question["value"].replace("<video>", "").strip()},
                {"role": "assistant", "content": answer["value"]},
            ],
            "videos": [f"VisCoP_Data/{directory}/{ref['clip']}" for directory in
                       ("egocentric_videos", "depth_egocentric_videos", "egocentric_foveated_videos")],
        }
        yield (json.dumps(converted, ensure_ascii=False) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ol617k", type=Path, required=True, help="Directory containing Online_Streamo/")
    parser.add_argument("--viscop", type=Path, required=True, help="Upstream egoview JSON file")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, records in [
        ("ego_timeqa", proactive("ego", args.ol617k)),
        ("llava_exo_sample", proactive("exo", args.ol617k)),
        ("viscop_combined", viscop(args.viscop)),
    ]:
        with tempfile.NamedTemporaryFile(dir=args.output, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                digest = hashlib.sha256()
                for line in records:
                    tmp.write(line)
                    digest.update(line)
                if digest.hexdigest() != EXPECTED[name]:
                    raise ValueError(f"{name} differs from the training input. Check upstream revisions.")
                tmp.flush()
                path.replace(args.output / f"{name}.jsonl")
            finally:
                path.unlink(missing_ok=True)
        print(f"Wrote {name}.jsonl", flush=True)


if __name__ == "__main__":
    main()
