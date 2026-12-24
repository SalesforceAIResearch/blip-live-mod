# Evaluation

[MM-ProBench](#mm-probench) · [ProactiveVideoQA](#proactivevideoqa) · [OVO-Timing](#ovo-timing) · [StreamGaze](#streamgaze) · [Results](results.md)

After [installation](../README.md#installation), download the [checkpoint](https://huggingface.co/Salesforce/blip-live-mod) from the repository root. For private repositories, sign in with `hf auth login` first. If you already have the model, set `CHECKPOINT` to its directory.

```bash
hf download Salesforce/blip-live-mod --local-dir BLIP-Live-MoD-4B
export CHECKPOINT=./BLIP-Live-MoD-4B
```

By default, `benchmarks.run` uses one GPU and saves predictions under `runs/<benchmark>/`. Use `--output` to choose a new directory for a different checkpoint or input. Add `--dry-run` to preview the commands.

## MM-ProBench

### Download the benchmark

Download the [questions and ground truth](https://huggingface.co/datasets/Salesforce/mm-probench) and [videos](https://huggingface.co/datasets/dreilly/MM-ProBench-data) into the same directory.

```bash
hf download Salesforce/mm-probench benchmark.jsonl SHA256SUMS --repo-type dataset --local-dir MM-ProBench
hf download dreilly/MM-ProBench-data --repo-type dataset --include "*.mp4" --local-dir MM-ProBench
```

Each video folder contains 151 MP4s. The three views share filenames, frame counts and a frame rate of 4 fps.

```text
MM-ProBench/
├── benchmark.jsonl
├── SHA256SUMS
├── rgb_videos/
├── depth_videos/
└── foveated_videos/
```

### Run inference and scoring

```bash
python -m benchmarks.run mm-probench --data MM-ProBench --checkpoint "$CHECKPOINT"
```

The script writes one record per question to `runs/mm-probench/predictions_00.jsonl` and prints gaze F1, reach F1 and their mean. Each turn includes the timestamp, raw response, alert flag, observed inputs and next modality selection.

<details>
<summary>Try one question before the full run</summary>

```bash
python -m benchmarks.mm_probench --checkpoint "$CHECKPOINT" \
  --annotation MM-ProBench/benchmark.jsonl --media MM-ProBench \
  --limit 1 --output runs/mm-probench-preview
```

Inspect `runs/mm-probench-preview/predictions_00.jsonl`. This command runs inference only. The scorer requires predictions for all 1,002 questions.

</details>

### What counts as an alert?

The model receives the question once, at the first observation at or after `query.posed_sec`. It observes the middle of each second, starting with RGB, and retains up to 32 rounds including the current observation. Each selection controls the following second. The model can keep answering until 30 seconds after the question or the end of the video, whichever comes first.

Only the scorer uses `gold.window_start` and `gold.window_end`. Both endpoints count.

- One alert in the window earns one true positive.
- All other alerts are false positives, including repeats inside the window.
- If no alert falls in the window, the question contributes one false negative.

To rescore saved predictions without loading the model, run the [scorer](../benchmarks/score.py) directly.

```bash
python -m benchmarks.score mm-probench runs/mm-probench --annotation MM-ProBench/benchmark.jsonl
```

<details>
<summary>Verify the downloaded files</summary>

Run these checks from the repository root. The [model checksums](../configs/checkpoint.sha256) cover the checkpoint files. The [benchmark manifest](../configs/mm-probench.sha256) verifies the checksum list for the annotations and all 453 videos.

```bash
(cd "$CHECKPOINT" && sha256sum -c -) < configs/checkpoint.sha256
(cd MM-ProBench && sha256sum -c - && sha256sum -c SHA256SUMS) < configs/mm-probench.sha256
```

</details>

## ProactiveVideoQA

Download [ProactiveVideoQA](https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA). Each split has an `anno.json` file and a `videos/` directory. For BLIP-Live-MoD, place matching files in `depth_videos/` for both splits and `foveated_videos/` for EGO.

### Prepare the views

If you need to generate the additional videos, [install the media extractors](training-media.md#install-the-media-extractors) first. Run only the lines for the split you need.

```bash
export PVQA=/path/to/ProactiveVideoQA
python training/media/prepare.py videos --rgb "$PVQA/EGO/videos" \
  --depth "$PVQA/EGO/depth_videos" --gaze "$PVQA/EGO/foveated_videos"
python training/media/prepare.py videos --rgb "$PVQA/WEB/videos" --depth "$PVQA/WEB/depth_videos"
```

EGO uses Depth Anything V2 ViT-L and GLC at the source frame rate. For WEB, the paper used separately supplied depth videos. Their extraction settings are unknown, so newly generated depth may give different results.

### Generate predictions

Set `PVQA` to the parent of `EGO/` and `WEB/`. Each command writes a merged `predictions.tsv`.

```bash
python -m benchmarks.run pvqa-ego --data "$PVQA"
python -m benchmarks.run pvqa-web --data "$PVQA"
```

EGO samples one frame per second and allows all seven input combinations. WEB uses four frames per second and chooses RGB, depth or both. Both make one decision per second with a 32-round history. WEB uses the evidence and modality prompt.

### Grade the answers

Only `--judge` calls the GPT-4.1 API. Set `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL`. The judge grades the distinct answers accumulated within each reference reply interval at temperature zero. Rerunning the command reuses completed judgments.

```bash
python -m benchmarks.run pvqa-ego --data "$PVQA" --judge
python -m benchmarks.run pvqa-web --data "$PVQA" --judge
```

The result is PAUC at ω = 0, 0.5 and 1. If you already have judgments, compute the scores offline with `python -m benchmarks.score pvqa-ego runs/pvqa-ego/predictions_scores.json`. For WEB, replace both occurrences of `pvqa-ego` with `pvqa-web`.

## OVO-Timing

Install FFmpeg with libx264 and GNU tar. The preparation command downloads the [RGB archive](https://huggingface.co/datasets/TianyiShe/OVO-Bench_data_chunked_videos/tree/a7674c87777be4d02677f9cb67dfc876eaa11777) and [timing annotations](https://huggingface.co/datasets/ZZQ987/VideoChat3_Eval_Online_Json/tree/a9354a4dc77966ae19060dfc876b91967e209d35/ovobench), then converts the 172 clips to 4 fps. Omit `--download` if you already have the extracted sources.

```bash
export OVO=/path/to/OVO-Bench
python -m benchmarks.prepare_ovo_rgb --data "$OVO" --download --rgb-only
```

For BLIP-Live-MoD, place depth videos in `$OVO/depth_chunked_videos_4fps/` with filenames matching `rgb_chunked_videos_4fps/`. The paper used separately supplied depth. If you need to generate a new set, [install the media extractors](training-media.md#install-the-media-extractors) and run the following command. These videos may differ from the originals.

```bash
python training/media/prepare.py videos --rgb "$OVO/rgb_chunked_videos_4fps" \
  --depth "$OVO/depth_chunked_videos_4fps"
```

Check the aligned pairs, then run inference and scoring.

```bash
python -m benchmarks.prepare_ovo_rgb --data "$OVO" --audit-only
python -m benchmarks.run ovo-timing --data "$OVO"
```

The scorer matches each detection at most once within ±2 seconds of a reference. It averages precision and recall across videos within each task, computes task F1 and reports mean F1 across CRR, REC and SSR.

<details>
<summary>Frame alignment and decoding</summary>

For each sample the converter takes the highest numbered cumulative chunk. Frame `k` uses source index `floor((k / 4) × source_fps)`, clamped at the last frame. Including the final annotated timestamp gave 202,948 RGB frames. Six reference depth clips ended one frame early, so the evaluator reuses their final depth frame.

The selector sees four temporal frames per decision and retains up to 128 temporal frames. CRR and REC use task-specific evidence prompts and greedy decoding. SSR uses a tutorial-step tracker and sampled decoding. Fixed-input controls use the benchmark streaming prompt.

</details>

## StreamGaze

Download the two proactive task files and original videos from [StreamGaze](https://huggingface.co/datasets/daeunni/StreamGaze). Arrange them under the directory passed to `--data`.

```text
qa/proactive_gaze_triggered_alert.json
qa/proactive_object_appearance_alert.json
videos/original_video/
videos/gaze_foveated_video/
```

The paper used 281 foveated videos paired with per-frame gaze coordinates. The public `*_viz.tar` files show gaze overlays. We have not verified a conversion to the foveated videos, so the gaze results require the original foveated set. [RGB controls](#fixed-inputs) can use the public videos alone.

```bash
python -m benchmarks.run streamgaze --data /path/to/StreamGaze
```

The model starts with up to 32 sparsely sampled frames, then makes decisions at 1 Hz beginning ten seconds before the first checkpoint. At each checkpoint, it answers a yes/no question using a copy of the current context. That answer stays out of subsequent decisions.

We report accuracy over answered checkpoints. The paper run answered 1,077 gaze-triggered alerts and 7,389 object-appearance alerts, skipping 20 and 75 respectively. Rerun the same command to resume an interrupted evaluation.

## Fixed inputs

Use a ProMM or VideoChat3 checkpoint with `--model promm` or `--model videochat3`. Both default to RGB. Use `--fixed` to select a supported combination such as `rgb+depth`. Only MM-ProBench and PVQA-EGO support all three inputs. StreamGaze supports RGB and gaze. PVQA-WEB and OVO-Timing support RGB and depth.

```bash
python -m benchmarks.run mm-probench --data /path/to/MM-ProBench \
  --model promm --checkpoint /path/to/ProMM --fixed rgb --output runs/promm-rgb
```

## Multiple GPUs

Preview the underlying commands with `--dry-run`. For MM-ProBench, PVQA and OVO, run the generation command once per GPU with a distinct `CUDA_VISIBLE_DEVICES`, a zero-based `--shard I` and the same `--shards N` and `--output`. Then run the printed merge and scoring commands once. For a short generation check, add `--limit 1` and use a separate output directory. Merging and scoring require complete predictions.

For StreamGaze, add `--gpus 0,1` to the printed `benchmarks.streamgaze.run` command to use two devices.
