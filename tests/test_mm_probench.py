"""Pin the MM-ProBench query boundary and exact-window multialert metric."""
import json

from benchmarks.mm_probench import run_episode
from benchmarks.score import mm_probench


class RecordingModel:
    max_rounds = 32

    def open(self, media, video):
        return 100.

    def reset(self, question, first_second):
        self.question = question, first_second
        self.rounds = []

    def observe(self, second, active):
        self.rounds.append((second, active))
        return {"time": second + .5, "fire": False}


def test_query_between_observation_centers():
    model = RecordingModel()
    output = run_episode(model, "clip", "Tell me when the cup is reachable.", 41.51, "media")
    assert model.question == ("Tell me when the cup is reachable.", 42)
    assert model.rounds[:31] == [(s, False) for s in range(11, 42)]
    assert [t["time"] for t in output["turns"]] == [s + .5 for s in range(42, 72)]


def test_duplicate_alert_and_inclusive_endpoints(tmp_path):
    queries, predictions = [], []
    for key, times in (("gaze", [1.5, 2.5, 3.5]), ("reach", [2.5])):
        queries.append({"sample_id": key, "onset_type": key,
                        "gold": {"window_start": 1.5, "window_end": 2.5}})
        predictions.append({"sample_id": key, "turns": [{"time": t, "fire": True} for t in times]})
    annotation = tmp_path / "benchmark.jsonl"
    annotation.write_text("\n".join(map(json.dumps, queries)))
    (tmp_path / "predictions_00.jsonl").write_text("\n".join(map(json.dumps, predictions)))
    scores = mm_probench(tmp_path, annotation)
    assert scores == {"gaze": 50., "reach": 100., "mean_f1": 75.}
