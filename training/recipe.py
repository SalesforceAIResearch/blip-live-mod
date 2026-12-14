"""The single-node training recipe shared by ProMM and BLIP-Live-MoD."""
import json
import os
from pathlib import Path

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import VideoChat3ModSelTokenizeFnConfig, VideoChat3MoPTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import VideoChat3MoPDense4BConfig
from xtuner.v1.train import ResumeConfig, TrainerConfig


def make_recipe(stage, base, manifest, work_dir, cache_dir, steps=None):
    tokenizer = {"promm": VideoChat3MoPTokenizeFnConfig, "selector": VideoChat3ModSelTokenizeFnConfig}[stage]
    model = VideoChat3MoPDense4BConfig(freeze_vision=True, freeze_language=True, probe_token_id=151669)
    model.text_config.lora_rank = 16
    model.text_config.lora_alpha = 32
    model.text_config.lora_dropout = 0.05
    max_length = 20480
    datasets = []
    for name, entry in json.loads(Path(manifest).read_text()).items():
        datasets.append({
            "dataset": DatasetConfig(
                name=name, anno_path=entry["anno_path"], media_root=entry["media_root"],
                sample_ratio=entry.get("sample_ratio", 1.), class_name="VLMJsonlDataset", cache_dir=cache_dir,
            ),
            "tokenize_fn": tokenizer(
                max_length=max_length, image_min_pixels=784, frame_min_pixels=784,
                image_max_pixels=19600, frame_max_pixels=19600,
                video_max_total_pixels=int(max_length * .8 * 4 * 28 * 28),
                video_min_frames=1, video_max_frames=12, video_sample_fps=entry.get("video_sample_fps", 2),
                processor_path=base, mop_modalities=["rgb", "depth", "gaze"],
                num_general_probes=8, num_specific_probes=8,
            ),
        })
    return TrainerConfig(
        load_from=base, tokenizer_path=base, work_dir=work_dir, model_cfg=model,
        resume_cfg=ResumeConfig(auto_resume=False), exp_tracker="tensorboard",
        fsdp_cfg=FSDPConfig(sp_size=1, recompute_ratio=1., vision_recompute_ratio=0., torch_compile=False),
        optim_cfg=AdamWConfig(lr=1e-4, weight_decay=0., foreach=False),
        dataloader_cfg=DataloaderConfig(dataset_config_list=datasets, pack_max_length=max_length,
                                       collator="videochat3_sft_collator", num_workers=8, pack_extra_buffer_size=20),
        lr_cfg=LRConfig(lr_type="cosine", warmup_ratio=.03, lr_min=1e-6),
        loss_cfg=CELossConfig(mode="chunk", chunk_size=1024, loss_reduction="square"),
        global_batch_size=16, total_epoch=1 if steps is None else None, total_step=steps,
        hf_interval=400 if steps is None else steps,
        checkpoint_interval=400 if steps is None else steps, checkpoint_maxkeep=1,
    )


# XTuner loads this module once per distributed process.
if "BLIP_TRAIN_CONFIG" in os.environ:
    trainer = make_recipe(**json.loads(Path(os.environ["BLIP_TRAIN_CONFIG"]).read_text()))
