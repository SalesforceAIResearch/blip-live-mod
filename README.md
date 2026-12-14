<h1 align="center">BLIP-Live-MoD</h1>

<p align="center"><strong>Learning to See Modalities on Demand for Proactive Streaming Video Understanding</strong></p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#mm-probench">MM-ProBench</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#training">Training</a>
</p>

**BLIP-Live-MoD** is a streaming video-language model that learns **when to respond** and **which modalities to observe next**. It starts with RGB. At each step it can request RGB, depth, a gaze-centered view, or any combination of the available inputs.

Our multimodal backbone, **ProMM**, uses learned probes to extract features from a frozen vision encoder. We measure how much each combination of views helps ProMM predict the reference answer. These scores teach BLIP-Live-MoD which modalities to request without hand-labeling each decision.

We also introduce [MM-ProBench](#mm-probench), a benchmark of 1,002 questions about gaze and reach in first-person video.

<a name="installation"></a>

## ⚙️ Installation

We use Python 3.11, PyTorch 2.6 and CUDA 12.4 on Linux. Run the following from the repository root.

```bash
conda create -n blip-live-mod python=3.11 -y
conda activate blip-live-mod
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -e .
pip install flash-attn==2.7.4.post1 --no-build-isolation
```

<a name="inference"></a>

## 💻 Inference

Public downloads for the **BLIP-Live-MoD checkpoint** and **MM-ProBench** are pending. If you have the weights locally, set `CHECKPOINT` to the directory containing `config.json` and the model weights.

```bash
export CHECKPOINT=/path/to/BLIP-Live-MoD
blip-live-mod --checkpoint "$CHECKPOINT" --rgb rgb.mp4 --depth depth.mp4 \
  --question "Let me know when the cup is within reach."
```

You can run the model with RGB alone. Add `--depth` for relative depth or `--gaze` for gaze-centered RGB. The streams must start together and have the same frame rate and frame count.

Each line of output shows what the model saw (`observed`), how it responded (`response`), and what it requested for the following second (`next`).

[Run the demo and inspect the output →](docs/quickstart.md)

<a name="mm-probench"></a>

## 🎯 MM-ProBench

MM-ProBench measures whether a model alerts the user at the right time. It pairs 151 EgoExo4D clips with synchronized RGB, depth and gaze-centered videos. We annotate two types of events.

- **Gaze** · 552 questions about when the wearer looks at a target object.
- **Reach** · 450 questions about when a target object comes within reach.

The model can issue multiple alerts. At most one alert per question counts as a hit, and it must fall inside the annotated window. All other alerts count as false positives. We report the mean of gaze F1 and reach F1.

<a name="evaluation"></a>

## ❄️ Evaluation

With `CHECKPOINT` set above, run MM-ProBench on one GPU.

```bash
pip install -e '.[eval]'
python -m benchmarks.run mm-probench --data /path/to/MM-ProBench
```

The script saves predictions to `runs/mm-probench/` and prints the scores. See the [evaluation guide](docs/evaluation.md) for all four benchmarks.

<a name="training"></a>

## 🏋️ Training

Both ProMM and BLIP-Live-MoD start from [VideoChat3-4B](https://huggingface.co/MCG-NJU/VideoChat3-4B). We train ProMM first, then use it to generate labels for BLIP-Live-MoD. Each label tells the model which views to request one step ahead.

### 🎥 Prepare the data

The training set combines [ViSCoP](training/media/sources/viscop.tsv), [Ego-TimeQA](training/media/sources/ego.tsv) and [LLaVA-Exo](training/media/sources/exo.tsv). Each link lists the exact training samples.

Follow the [data setup instructions](docs/training-media.md) to configure Ego4D access, the gaze model and `DATA_ROOT`. One command downloads the source videos and generates the additional views.

```bash
python training/media/prepare.py all --gpus 8
```

### 🔥 Train the models

Run the stages in order using the same `DATA_ROOT`. The reference run used eight GPUs on one node.

```bash
pip install ./third_party/xtuner
python training/run.py prepare
python training/run.py promm
python training/run.py labels --gpus 8
python training/run.py selector
```

Use `$DATA_ROOT/runs/blip-live-mod/final` for all four benchmarks. See the [training guide](docs/training.md) for label selection and training settings.

## 🙏 Acknowledgments

Our implementation builds on [VideoChat3](https://github.com/MCG-NJU/VideoChat3) and [Mixture of Probes](https://github.com/Sony/MoP).
