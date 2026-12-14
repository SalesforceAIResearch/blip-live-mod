"""The streaming CLI is a JSON-lines interface even with chatty HF checkpoints."""
import json
import sys

from blip_live_mod import stream


def test_cli_separates_diagnostics(monkeypatch, capsys):
    def observe(*args, **kwargs):
        print("model loaded")
        yield {"time": 0.5, "observed": "rgb", "response": "</Silence>", "next": "depth"}

    monkeypatch.setattr(stream, "observe", observe)
    monkeypatch.setattr(sys, "argv", ["blip-live-mod", "--checkpoint", "weights", "--question", "When?", "--rgb", "a.mp4"])
    stream.main()
    out, err = capsys.readouterr()
    assert json.loads(out)["next"] == "depth"
    assert "model loaded" in err
