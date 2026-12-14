"""Score saved benchmark outputs. All reported metrics are percentages."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def mm_probench(directory, annotation):
    entries = [json.loads(line) for line in annotation.read_text().splitlines() if line.strip()]
    samples = {s["sample_id"]: s for s in entries}
    if len(samples) != len(entries):
        raise ValueError("Duplicate annotation sample IDs")
    counts = {"gaze": [0, 0, 0], "reach": [0, 0, 0]}
    seen = set()
    for shard in sorted(directory.glob("predictions_*.jsonl")):
        with shard.open() as stream:
            for row in map(json.loads, stream):
                key = row["sample_id"]
                if key in seen:
                    raise ValueError(f"Duplicate prediction for {key}")
                seen.add(key)
                sample = samples[key]
                start, end = sample["gold"]["window_start"], sample["gold"]["window_end"]
                fires = [t["time"] for t in row["turns"] if t["fire"]]
                hit = any(start <= time <= end for time in fires)
                group = counts[sample["onset_type"]]
                group[0] += int(hit)
                group[1] += len(fires)
                group[2] += 1
    if not seen or seen != samples.keys():
        raise ValueError(f"Found {len(seen)} predictions for {len(samples)} annotations")
    scores = {group: 200 * hit / (alerts + questions) if questions else 0.
              for group, (hit, alerts, questions) in counts.items()}
    scores["mean_f1"] = mean(scores.values())
    return scores


def ovo_timing(path):
    # The benchmark averages per-video precision and recall within each task,
    # then computes the task F1 from those two averages.
    tasks = {name: [] for name in ("CRR", "REC", "SSR")}
    with path.open(newline="") as stream:
        csv.field_size_limit(2**30)
        for row in csv.DictReader(stream, delimiter="\t"):
            times = list(map(float, json.loads(row["gt_timestamp"])))
            obj = json.loads(row["prediction"])
            if obj.get("checked_detections"):
                detections = [item["time"] for item in obj["checked_detections"]]
            elif isinstance(obj.get("detections"), list):
                detections = obj["detections"]
            else:
                detections = [item["time"] for item in obj.get("response_events", [])]
            remaining = list(map(float, detections))
            for target in times:
                for index, time in enumerate(remaining):
                    if abs(time - target) <= 2:
                        remaining.pop(index)
                        break
            hits = len(detections) - len(remaining)
            tasks[row["task"]].append((hits / len(detections) if detections else 0.,
                                       hits / len(times) if times else 0.))
    scores = {}
    for name, samples in tasks.items():
        if not samples:
            raise ValueError(f"No {name} samples")
        precision, recall = (100 * mean(values) for values in zip(*samples))
        scores[name] = dict(precision=precision, recall=recall,
                            f1=2*precision*recall/(precision+recall) if precision+recall else 0.)
    scores["mean_f1"] = mean(group["f1"] for group in scores.values())
    return scores


def score(benchmark, predictions, annotation=None):
    if benchmark == "mm-probench":
        if annotation is None:
            raise ValueError("MM-ProBench scoring requires --annotation")
        return mm_probench(predictions, annotation)
    if benchmark == "ovo-timing":
        return ovo_timing(predictions)
    if benchmark == "streamgaze":
        from .streamgaze_metrics import accuracy_stats
        files = {"gta": "proactive_gaze_triggered_alert_output.json",
                 "oaa": "proactive_object_appearance_alert_output.json"}
        return {k: accuracy_stats(json.loads((predictions / f).read_text()))["accuracy"]
                for k, f in files.items()}
    if benchmark not in ("pvqa-ego", "pvqa-web"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    from .pvqa import _stat_metric
    rows = json.loads(predictions.read_text())
    if not rows:
        raise ValueError("No scored videos")
    return {f"omega={w}": round(100 * _stat_metric(rows, omega=w)["mean_auc"], 2)
            for w in (0, .5, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("mm-probench", "streamgaze", "pvqa-ego", "pvqa-web", "ovo-timing"))
    parser.add_argument("predictions", type=Path, help="Shards (MM-ProBench), task JSON directory (StreamGaze), judged *_scores.json (PVQA) or merged TSV (OVO)")
    parser.add_argument("--annotation", type=Path, help="MM-ProBench benchmark.jsonl")
    args = parser.parse_args()
    print(json.dumps(score(args.benchmark, args.predictions, args.annotation), indent=2))


if __name__ == "__main__":
    main()
