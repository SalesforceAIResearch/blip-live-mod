"""Add the initial masked RGB modality spans used to build Exo selector records."""
import argparse
import json

from training.data.output import new_jsonl


def rewrite(rec):
    n_turns = n_loss = 0
    flags, strings = [], []
    for m in rec["messages"]:
        if m.get("role") != "assistant":
            continue
        content = m["content"]
        assert isinstance(content, str) and content.startswith("</"), \
            f"[id={rec.get('id')}] unexpected assistant turn: {content!r}"
        head, sep, tail = content.partition(" ")
        m["content"] = f"{head} <mod>rgb</mod>" + (f" {tail}" if sep and tail else "")
        act_loss = bool(m.get("loss", True))
        m["loss"] = act_loss              # act_loss OR mod_loss(False)
        flags.append([act_loss, False])
        strings.append(" <mod>rgb</mod>")
        n_turns += 1
        n_loss += act_loss
    rec["modsel_flags"] = flags
    rec["modsel_strings"] = strings
    return rec, n_turns, n_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="llava_exo_sample_rgbmop.jsonl")
    ap.add_argument("--out", default="llava_exo_sample_rgbmop_modsel.jsonl")
    args = ap.parse_args()

    n = tot_turns = tot_loss = 0
    with open(args.src) as f, new_jsonl(args.out) as g:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out, nt, nl = rewrite(rec)
            # invariants: one flag/string per assistant turn; loss flag == act (mod always masked)
            assert len(out["modsel_flags"]) == len(out["modsel_strings"]) == nt
            g.write(json.dumps(out) + "\n")
            n += 1
            tot_turns += nt
            tot_loss += nl
    print(f"wrote {n} records -> {args.out}")
    print(f"assistant turns: {tot_turns} | loss-enabled (act): {tot_loss} "
          f"({100 * tot_loss / max(tot_turns, 1):.1f}%) | modality-supervised: 0 (all masked)")


if __name__ == "__main__":
    main()
