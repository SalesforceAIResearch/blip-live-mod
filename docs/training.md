# Training BLIP-Live-MoD

**ProMM** learns to answer questions from a fixed set of video streams. We use it to measure which streams help answer each question. **BLIP-Live-MoD** learns to request those streams one second ahead. Both models start from the same VideoChat3-4B weights.

## Train the main model

Follow the [installation instructions](../README.md#installation) and [prepare the training videos](training-media.md). Keep `DATA_ROOT` set to the directory you used for the videos. Run these commands in order from the repository root.

```bash
python -m pip install ./third_party/xtuner
python training/run.py prepare
python training/run.py promm
python training/run.py labels --gpus 8
python training/run.py selector
```

Training defaults to **8 GPUs on one node**. Label generation defaults to one GPU, so we pass `--gpus 8` to score eight shards in parallel.

| Stage | What it does | Output under `$DATA_ROOT` |
|---|---|---|
| `prepare` | Downloads and verifies VideoChat3-4B, adds the probe token and formats the conversations | `base-promm/`, `prepared/` |
| `promm` | Trains the teacher | `runs/promm/final` |
| `labels` | Scores the input choices and builds next-turn targets | `teacher-scores/`, `prepared/*-selector.jsonl` |
| `selector` | Trains BLIP-Live-MoD with those targets | `runs/blip-live-mod/final` |

Use `$DATA_ROOT/runs/blip-live-mod/final` as your [evaluation checkpoint](evaluation.md). Each `final` link points to the completed Hugging Face export. The reference runs ended at `hf-406` for ProMM and `hf-465` for BLIP-Live-MoD.

### Running individual stages

- **Preview** any stage with `--dry-run`. Pass `--data-root PATH` to override `DATA_ROOT`.
- **Check training** with `python training/run.py promm --steps 1`. This tests data loading, training and export in a separate directory, `runs/promm-check-1/`.
- **Reuse a teacher** by passing `--teacher /path/to/export` to `labels` after `prepare`.
- **Resume labeling** by repeating the same command with the same teacher, data and GPU count. Training requires a fresh run directory.

## How we train

| Dataset | Examples per epoch | ProMM inputs | BLIP-Live-MoD inputs |
|---|---:|---|---|
| ViSCoP captions | 28,176 | RGB, plus depth and gaze sampled independently at 50% | Same as ProMM |
| Ego-TimeQA | 9,431 | RGB | Any of the seven combinations of RGB, depth and foveated RGB |
| LLaVA-Exo | 9,431 | RGB | RGB, depth or both |

For each second from question to answer, ProMM sees the middle frame of each candidate stream. We score the reference answer by the geometric mean of its token probabilities after `</Response>`, then subtract the score with just the question. The reference run scored 9,268 Ego and 5,472 Exo examples. All examples remain in training.

- **Ego** keeps RGB unless another choice improves the score by at least 0.001.
- **Exo** requires a positive score and a lead of at least 0.003 over the second choice. The scorer reads RGB frames and depth videos. Training reads both streams from video.
- **Selection loss** applies to every eligible switch. When the input stays the same, we supervise 2.7% of eligible RGB turns and 10.8% of other eligible turns. The modality mask is independent of the mask for interaction and answer tokens.

<details>
<summary>Training settings and checkpoint format</summary>

Both runs use the same [training recipe](../training/recipe.py) with [different dataset manifests](../training/manifests). Keep `videochat3-4b/` alongside `base-promm/`, which links to the original weight shards.

| Setting | Value |
|---|---|
| Frozen weights | Vision encoder and base language model |
| Language adapters | LoRA rank 16, alpha 32, dropout 0.05 |
| Probes | 8 general and 8 specific per modality, disentanglement coefficient 100 |
| Schedule | One epoch, global batch size 16, packed sequences of up to 20,480 tokens |
| Optimizer | AdamW, zero weight decay |
| Learning rate | 3% warmup, cosine decay from 0.0001 to 0.000001 |

Use `--gpus` to change the training GPU count to a divisor of 16. The export merges LoRA updates into the base weights. Transformers may report unused adapter tensors when loading it.

</details>
