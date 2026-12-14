"""Score Ego-TimeQA answer likelihood with each of the seven modality subsets."""
import argparse
import json
import os
from pathlib import Path
import time

from training.labels.checkpoint import completed_indices
from training.labels.ego_event import parse_sample, scorable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", default="labels_v2_full")
    ap.add_argument("--history", type=int, default=1, help="K: window length in turns (1=stateless single frame)")
    ap.add_argument("--limit", type=int, default=0, help="cap #samples this shard (smoke test)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--device", default="auto", help="HF device map; use cpu for a short SDPA check")
    args = ap.parse_args()
    os.environ["BLIP_EGO_FRAMES"] = str(Path(args.frames).resolve())
    if not 0 <= args.shard < args.nshards or args.history < 1 or args.limit < 0:
        ap.error("Invalid shard, history length or sample limit")
    K = args.history
    os.makedirs(args.out, exist_ok=True)
    outp = os.path.join(args.out, f"labels_shard{args.shard:02d}.jsonl")

    done = completed_indices(Path(outp), "id")

    samples = []
    for i, line in enumerate(open(args.src)):
        if i % args.nshards != args.shard:
            continue
        s = parse_sample(json.loads(line))
        if not scorable(s):
            continue
        if s["id"] in done:
            continue
        samples.append(s)
    if args.limit:
        samples = samples[:args.limit]
    print(f"[shard {args.shard}/{args.nshards}] {len(samples)} samples to do ({len(done)} already done)", flush=True)

    if not samples:
        return
    from training.labels import teacher as H

    mop = H.load(args.model, args.device)
    fout = open(outp, "a")
    t0 = time.time()
    nturn = 0
    n_empty = 0
    for si, s in enumerate(samples):
        clip, query, ans = s["clip"], s["query"], s["answer"]
        blind = [{"role": "system", "content": H.SYSTEM},
                 {"role": "user", "content": [{"type": "text", "text": f'Question: "{query}"'}]}]
        base = H._answer_seqprob(mop, blind, ans)
        window = []
        for t in range(s["qturn"], s["rturn"] + 1):
            contrib = {}
            for lab, mods in H.MOP_CONFIGS.items():
                sp = H.contrib_seqprob(mop, query, ans, t, clip, mods, [H.MOD[mm][1] for mm in mods], True, K)
                contrib[lab] = None if sp != sp else round(sp - base, 5)
            valid = {k: v for k, v in contrib.items() if v is not None}
            amax = max(valid, key=valid.get) if valid else None
            if amax is None:
                n_empty += 1
            window.append({"t": t, "contrib": contrib, "argmax": amax})
            nturn += 1
        rec = dict(id=s["id"], clip=clip, query=query, answer=ans, qturn=s["qturn"], rturn=s["rturn"],
                   standby=s["standby"], nturns=s["nturns"], baseline=round(base, 5),
                   label_version="seven-choice-v2", window=window)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        if si % 20 == 0:
            el = time.time() - t0
            r = nturn / max(el, 1e-9)
            eta = (len(samples) - si - 1) / max((si + 1) / max(el, 1e-9), 1e-9)
            print(f"  [{args.shard}] {si + 1}/{len(samples)} turns={nturn} {r:.2f} turn/s "
                  f"empty={n_empty} eta={eta/60:.0f}m", flush=True)
    print(f"[shard {args.shard}] DONE {len(samples)} samples, {nturn} turns in {time.time()-t0:.0f}s "
          f"({n_empty} empty-argmax turns)", flush=True)


if __name__ == "__main__":
    main()
