# Streaming inference

[Install BLIP-Live-MoD](../README.md#installation) and [download the checkpoint](../README.md#inference). Run the commands from the repository root. For MM-ProBench, use the [benchmark instructions](evaluation.md#mm-probench).

## Try the demo

Create an eight-second clip of a ball crossing a line, with matching RGB and synthetic depth videos.

```bash
export CHECKPOINT=./BLIP-Live-MoD-4B
python examples/make_demo.py example-video
blip-live-mod --checkpoint "$CHECKPOINT" \
  --rgb example-video/rgb.mp4 --depth example-video/depth.mp4 \
  --question "Tell me when the ball crosses the line."
```

The command prints one JSON record per second. Here is the first decision from a CPU run.

```json
{"time": 0.5, "observed": "rgb", "response": "</Silence>", "next": "rgb"}
```

To save the stream, append `> predictions.jsonl` to the inference command.

| Field | How to read it |
|---|---|
| `time` | Timestamp in seconds, starting at 0.5 |
| `observed` | Input views for this second |
| `response` | Raw model output, including the response state and modality selection |
| `next` | Views to read one second later |

`</Silence>` means the model is waiting. `</Standby>` means it has seen something relevant but needs more information. `</Response>` introduces the answer.

## Use your own videos

Start with `--rgb`. Add either or both of the other streams to let the model switch views. Match the start time, constant frame rate and frame count across files.

| `--rgb` | `--depth` | `--gaze` |
|:---:|:---:|:---:|
| ![First-person RGB view of a kitchen counter](assets/rgb.gif) | ![Relative depth of the same scene](assets/depth.gif) | ![RGB warped around the cook’s gaze](assets/gaze.gif) |
| Original video | Grayscale relative depth | Gaze-centered RGB |

The gaze input is a foveated video. If you have only RGB, [set up the extractors](training-media.md#install-the-media-extractors) to estimate depth and gaze from the videos in a folder.

```bash
python training/media/prepare.py videos --rgb clips/rgb --depth clips/depth --gaze clips/gaze
```

Omit `--gaze` for third-person footage. MM-ProBench already includes all three views and uses recorded gaze.

## Short runs

Use `--seconds 3` to process just the first three seconds. For CPU inference, install CPU builds of PyTorch and torchvision followed by `pip install -e .`, skip FlashAttention and add `--device cpu` to the inference command.
