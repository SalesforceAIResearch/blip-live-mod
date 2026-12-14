# Prepare the training data

[prepare.py](../training/media/prepare.py) downloads the original RGB videos and annotations, selects the training examples, and generates depth and foveated RGB locally. The manifests below list the exact clips and annotation rows in training order.

| Dataset | Examples | RGB sources | Generated views |
| --- | ---: | --- | --- |
| [Ego-TimeQA](../training/media/sources/ego.tsv) | 9,431 | 4,039 Ego4D clips | Depth and gaze |
| [LLaVA-Exo](../training/media/sources/exo.tsv) | 9,431 | 7,873 LLaVA-Video clips | Depth |
| [ViSCoP egoview](../training/media/sources/viscop.tsv) | 28,176 | 9,392 egocentric clips | Depth and gaze |

## Install the media extractors

Start with the [CUDA environment](../README.md#installation). Install Git and FFmpeg with libx264. For the full training set, choose a volume with several terabytes free for videos and intermediate frames.

For gaze, download the [GLC Ego4D weights](https://drive.google.com/file/d/1zQdZuV4OowEJxBZAAWr_MuZcN7LJujOw/view). For depth alone, skip the download and the `GLC_CHECKPOINT` line below.

```bash
export DATA_ROOT=/path/to/data
export GLC_CHECKPOINT=/path/to/ego4d_glc.pyth
python -m pip install -r training/media/requirements.txt
python training/media/prepare.py setup
```

Setup installs [Depth Anything V2 Large](https://github.com/DepthAnything/Depth-Anything-V2) and [GLC](https://github.com/BolinLai/GLC) under `$DATA_ROOT/upstream`, downloads the depth weights and checks the model files. For [evaluation](evaluation.md) or [your own videos](quickstart.md#use-your-own-videos), you can stop here.

## Build the training set

Request [Ego4D access](https://ego4d-data.org/docs/start-here/), obtain the v2 clips manifest and configure the AWS CLI with your Ego4D credentials. In the same shell, set the profile name and manifest path, then run the full pipeline.

```bash
export AWS_PROFILE=ego4d
export EGO4D_MANIFEST=/path/to/ego4d/v2/clips/manifest.csv
python training/media/prepare.py all --gpus 8
```

Use `--gpus` to set the number of GPUs on one machine (default 1). Add `--dry-run` to preview the steps. Rerunning the command reuses existing downloads and completed clips.

To run a single stage, replace `all` with its name.

| Stage | What it produces under `$DATA_ROOT` |
| --- | --- |
| `setup` | Extractor code and weights in `upstream/` |
| `download` | [OL617K](https://huggingface.co/datasets/MCG-NJU/VideoChat3-OL617k) annotations, Ego4D, [LLaVA-Video](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) and [ViSCoP](https://huggingface.co/datasets/dreilly/ViSCoP_data) sources in `upstream/` |
| `annotations` | Three JSONL files in `source/`, verified against the original training inputs |
| `ego` | RGB, depth and gaze frames in `train_frames/ego_timeqa*` |
| `exo` | RGB frames in `train_frames/llava/` and paired MP4s with frame counts in `train_videos/` |
| `viscop` | RGB links, depth videos, gaze videos and coordinates in `VisCoP_Data/` |

Continue with [training](training.md) using the same `DATA_ROOT`. Keep the ViSCoP originals in place because the RGB links point to them.

<details>
<summary>Reuse local sources</summary>

Place or symlink existing files under `$DATA_ROOT/upstream/` before running the pipeline.

| Path | Contents |
| --- | --- |
| `ol617k/Online_Streamo/` | The annotation shards listed in the Ego and Exo manifests |
| `ego4d_clips/` | One `<exported_clip_uid>.mp4` per Ego4D clip |
| `llava/` | One `<clip>.mp4` per Exo manifest path, including its subset directory |
| `viscop/` | `train-instr_viscop_egoview.json` and `egocentric_videos/` |

If all Ego4D clips are present, you can skip the AWS and manifest settings. To work offline with all sources and extractors in place, run `annotations`, `ego`, `exo` and `viscop` separately.

</details>

<details>
<summary>How the views were generated</summary>

- **Ego-TimeQA** uses the start and end times in each clip ID. FFmpeg samples at 4 fps. GLC predicts gaze on native-resolution frames. Depth uses native RGB for 9,038 intervals and resized RGB for the [remaining 393](../training/media/sources/ego-depth-640.txt). All stored training views have a maximum long side of 640 pixels.
- **LLaVA-Exo** uses the same resized 4-fps frames for both views. RGB uses H.264 at CRF 14 and depth uses MPEG-4 Part 2. The original manifests each contained 3,441,873 frames.
- **ViSCoP** uses the original frame rate. The published depth archive contains exocentric views, so the script generates depth from the egocentric RGB clips.

Depth is normalized per frame to 8-bit grayscale. Gaze is RGB warped around the predicted gaze point using a hyperbolic transform (α = 2, p = 2, radius √2). GLC processes eight-frame windows and interpolates gaze coordinates between samples. Codec versions can change compressed pixels.

</details>
