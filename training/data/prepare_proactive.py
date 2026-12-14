"""Insert a probe block in each visual turn of a proactive RGB conversation."""
import argparse
import json

from training.data.output import new_jsonl

VIDEO_CONTEXT = "<VIDEO_CONTEXT>"
PROBE_CONTEXT = "<PROBE_CONTEXT>"


def convert_sample(rec, max_turns=0):
    msgs = rec["messages"]
    if max_turns and max_turns > 0:
        # Keep complete user/assistant pairs when producing a short sample.
        kept, vid_count = [], 0
        for m in msgs:
            kept.append(m)
            if m.get("role") == "user" and isinstance(m.get("content"), list) \
               and any(c.get("type") == "video_url" for c in m["content"]):
                vid_count += 1
            if vid_count >= max_turns and m.get("role") == "assistant":
                break
        msgs = kept
        rec["messages"] = msgs
    n_videos = 0
    for m in msgs:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            has_vid = any(c.get("type") == "video_url" for c in m["content"])
            if not has_vid:
                continue
            for c in m["content"]:
                if c.get("type") == "text" and VIDEO_CONTEXT in c["text"]:
                    # one probe block per <VIDEO_CONTEXT> in this turn (turns have exactly one)
                    c["text"] = c["text"].replace(VIDEO_CONTEXT, VIDEO_CONTEXT + PROBE_CONTEXT)
            n_videos += sum(1 for c in m["content"] if c.get("type") == "video_url")
    rec["mop_modality_ids"] = [0] * n_videos
    rec["mop_example_ids"] = list(range(n_videos))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_turns", type=int, default=0)
    args = ap.parse_args()
    n = 0
    with open(args.src) as f, new_jsonl(args.out) as g:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = convert_sample(json.loads(line), max_turns=args.max_turns)
            g.write(json.dumps(rec) + "\n")
            n += 1
    print(f"wrote {n} -> {args.out}")


if __name__ == "__main__":
    main()
