import types
from typing import cast, Callable
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF

from xtuner.v1.model.moe.moe import MoEModelOutputs
from xtuner.v1.model.moe.moe import SequenceContext
from xtuner.v1.ops.comm import split_for_sequence_parallel
from xtuner.v1.utils import get_logger, get_padding_length, get_device
from xtuner.v1.model import BaseModel

from .modeling_vision import VideoChat3MoPVisionModel, init_world_mesh
from .modeling_projector import VideoChat3MoPMultiModalProjector
from typing_extensions import override
from xtuner.v1.config import FSDPConfig
from .videochat3_config import VideoChat3MoPBaseConfig
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.loss import CELossContext
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
    fully_shard,
)

DEVICE = get_device()
logger = get_logger()


def to_hf_key_list_wrapper(fn: Callable[[str], list[str]], convertor: Callable[[str], str]):
    def wrapper(self, *args, **kwargs):
        return [convertor(i) for i in fn(*args, **kwargs)]
    return wrapper


class VideoChat3MoPForConditionalGeneration(BaseModel):
    def __init__(self, config: VideoChat3MoPBaseConfig):
        super().__init__()
        self.config = config

        vision_config = config.vision_config
        text_config = config.text_config

        self.vision_tower = VideoChat3MoPVisionModel(vision_config)
        self.multi_modal_projector = VideoChat3MoPMultiModalProjector(config.projector_config)
        self.language_model = text_config.build()

        # TODO(YHC): This is a hack to make the language model compatible with HF
        _hf_prefix = "model.language_model."
        self.language_model.to_hf_key_list = types.MethodType(to_hf_key_list_wrapper(  # type: ignore
            fn=self.language_model.to_hf_key_list,
            convertor=lambda x: x.replace('model.', _hf_prefix)),
            self.language_model)
        self.language_model._init_load_spec()

        # ---- Mixture of Probes (MoP) ----
        # Attach the prober UNDER the vision tower so (a) build_optimizer captures it as a
        # vision param, (b) fully_shard shards it with the vision tower, and (c) its save keys
        # live under `model.vision_tower.mop_prober.*`. Re-init the vision load spec so those
        # keys are registered (they are simply "missing" when loading the base HF checkpoint).
        self.mop_enabled = getattr(config, "mop_enabled", False)
        if self.mop_enabled:
            from .modeling_mop import VideoChat3MoPProber
            self.vision_tower.mop_prober = VideoChat3MoPProber(
                hidden_dim=vision_config.hidden_size,
                num_heads=vision_config.num_attention_heads,
                text_hidden_size=config.projector_config.text_hidden_size,
                connector_hidden=config.probe_connector_hidden,
                modalities=config.mop_modalities,
                num_general_probes=config.num_general_probes,
                num_specific_probes=config.num_specific_probes,
                num_layers=vision_config.num_hidden_layers,
                probe_disentangle_weight=config.probe_disentangle_weight,
                attn_bias=True,
            )
            self.vision_tower._init_load_spec()  # refresh to include mop_prober.* keys

        self.img_context_token_id = config.image_token_id
        self.video_context_token_id = config.video_token_id
        self.vision_start_token_id = config.vision_start_token_id
        self.vision_end_token_id = config.vision_end_token_id
        self.probe_token_id = getattr(config, "probe_token_id", None)
        self.mop_modalities = list(getattr(config, "mop_modalities", []))
        self._hf_path: Path | None = None

        # Note: global load spec mapping for save_hf
        self.load_spec_mapping = {}
        for key, value in self.vision_tower.load_spec_mapping.items():
            self.load_spec_mapping['vision_tower.' + key] = value
        for key, value in self.multi_modal_projector.load_spec_mapping.items():
            self.load_spec_mapping['multi_modal_projector.' + key] = value
        for key, value in self.language_model.load_spec_mapping.items():
            self.load_spec_mapping['language_model.' + key] = value

        self._freeze_modules()

    def _freeze_modules(self):
        freeze_vision = self.config.freeze_vision
        if freeze_vision:
            self.vision_tower.requires_grad_(False)
            self.vision_tower.eval()
            logger.info("Freeze vision tower")
            # MoP: the prober trains even when the ViT backbone is frozen.
            if getattr(self.vision_tower, "mop_prober", None) is not None:
                self.vision_tower.mop_prober.requires_grad_(True)
                self.vision_tower.mop_prober.train()
                logger.info("MoP prober kept trainable (vision backbone frozen)")
        freeze_projector = self.config.freeze_projector
        if freeze_projector:
            self.multi_modal_projector.requires_grad_(False)
            self.multi_modal_projector.eval()
            logger.info("Freeze multi modal projector")
        freeze_language = self.config.freeze_language
        if freeze_language:
            self.language_model.requires_grad_(False)
            _lora_on = bool(getattr(self.language_model.config, "lora_rank", 0)) and self.language_model.config.lora_rank > 0
            if _lora_on:
                # LoRA: base LLM frozen, but adapters keep training. Keep train() mode so lora_dropout
                # and gradients work (do NOT eval()).
                n_lora = 0
                for name, p in self.language_model.named_parameters():
                    if "lora_A" in name or "lora_B" in name:
                        p.requires_grad_(True)
                        n_lora += 1
                self.language_model.train()
                logger.info(f"Freeze language model BASE; kept {n_lora} LoRA params trainable")
            else:
                self.language_model.eval()
                logger.info("Freeze language model")

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        float8_handler: Float8Handler | None = None,
    ):
        self.fsdp_config = fsdp_config
        # TODO: 判断其余模块是否已经被 fsdp 切分了
        # NOTE: 暂时只能在这个地方进行 checkpoint_wrapper
        # TODO: 当只训练某个部分时候，不能开启 checkpoint，否则 grad 是 None, 后续有需要再支持。
        # self.multi_modal_projector = checkpoint_wrapper(self.multi_modal_projector,  # type: ignore
        #                                                     checkpoint_impl=CheckpointImpl.REENTRANT)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype
        )

        self.fsdp_mesh = init_world_mesh()
        # Note: 非常关键，不能删除这个 assert
        assert self.fsdp_mesh is not None

        fully_shard(
            self,
            mesh=self.fsdp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
        )

        self.language_model.embed_tokens.set_modules_to_forward_prefetch(   # type: ignore
            [self.vision_tower.encoder.blocks[0]])
        self.vision_tower.encoder.blocks[-1].set_modules_to_forward_prefetch(   # type: ignore
            [self.multi_modal_projector])
        self.multi_modal_projector.set_modules_to_forward_prefetch([self.language_model])  # type: ignore
        self.language_model.set_modules_to_forward_prefetch([self.language_model.layers["0"]])  # type: ignore
        self._to_empty_meta()
        return self

    def from_hf(self, hf_path: str | Path, strict=True):
        self._hf_path = Path(hf_path)

        if isinstance(hf_path, Path):
            hf_path = str(hf_path)

        _, _, missing_llm_keys = self.language_model.from_hf(hf_path, strict=False)
        _, _, missing_vision_keys = self.vision_tower.from_hf(hf_path, strict=False)
        _, _, missing_project_keys = self.multi_modal_projector.from_hf(hf_path, strict=False)

        missing = missing_llm_keys | missing_vision_keys | missing_project_keys
        # MoP params are absent from the original base HF checkpoint, but they are present in
        # trained MoP exports such as hf-406.  Only initialize the prober when its tensors were
        # actually missing: doing this unconditionally silently erased a trained prober when a
        # later stage was initialized from a trained MoP checkpoint.
        if getattr(self.vision_tower, "mop_prober", None) is not None:
            missing_prober = {k for k in missing_vision_keys if "mop_prober" in k}
            missing = {k for k in missing if "mop_prober" not in k}
            if missing_prober:
                self.vision_tower.mop_prober.init_weights()
                try:
                    self.vision_tower.mop_prober.init_interactions_from_encoder(self.vision_tower.encoder)
                    logger.info(
                        "MoP: source checkpoint has no prober; initialized probe cross-attn "
                        "from frozen ViT self-attn (split wqkv)."
                    )
                except Exception as e:  # pragma: no cover
                    logger.warning(
                        f"MoP: init cross-attn from encoder failed ({e}); using default normal init."
                    )
            else:
                logger.info("MoP: preserving trained prober loaded from source checkpoint.")
        # LoRA: lora_A/lora_B are absent from the base HF checkpoint by design; init them (DTensor-safe)
        # and exclude from the strict check. Base linear weights already loaded normally (same key names).
        if bool(getattr(self.language_model.config, "lora_rank", 0)) and self.language_model.config.lora_rank > 0:
            from xtuner.v1.module.linear.lora import init_lora_params
            missing = {k for k in missing if "lora_A" not in k and "lora_B" not in k}
            init_lora_params(self.language_model)
            logger.info("LoRA: initialized lora_A/lora_B (excluded from strict HF load).")
        if strict:
            if missing:
                raise RuntimeError(f"Missing parameters from {hf_path}: {list(missing)}. ")

    def _patch_hf_export(self, hf_dir):
        if dist.is_initialized():
            error = [None]
            # Every rank may write copied trust-remote-code files. Patch only
            # after all ranks have completed the immediately preceding save.
            dist.barrier()
            if dist.get_rank() == 0:
                try:
                    from .hf_variable_n_patch import patch_hf_export

                    patch_hf_export(hf_dir)
                    logger.info("MoP: patched HF export for variable-modality streaming eval.")
                except Exception as exc:  # propagate instead of hanging at a later barrier
                    error[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(error, src=0)
            if error[0] is not None:
                raise RuntimeError(f"failed to patch MoP HF export: {error[0]}")
        else:
            from .hf_variable_n_patch import patch_hf_export

            patch_hf_export(hf_dir)
            logger.info("MoP: patched HF export for variable-modality streaming eval.")

    def finalize_hf_export(self, hf_dir):
        """Reapply runtime patches after the engine saves its processor files."""
        self._patch_hf_export(hf_dir)

    def save_hf(self, hf_dir, save_dtype=torch.bfloat16):
        def save_and_patch():
            result = BaseModel.save_hf(self, hf_dir, save_dtype=save_dtype)
            self._patch_hf_export(hf_dir)
            return result

        _lora_on = bool(getattr(self.language_model.config, "lora_rank", 0)) and self.language_model.config.lora_rank > 0
        if not _lora_on:
            return save_and_patch()
        # LoRA: fold ΔW into the (frozen) base weights so the export is a standard, LoRA-free HF
        # checkpoint (our trust_remote_code eval has no LoRA modules). Un-merge afterwards so live
        # training weights are unchanged. The now-redundant lora_A/lora_B tensors are still written but
        # ignored by the base modeling at load (strict=False). Do NOT reload this export into a LoRA model.
        from xtuner.v1.module.linear.lora import merge_lora_into_base, unmerge_lora_from_base
        logger.info("LoRA: merging adapters into base weights for HF export (will un-merge after save).")
        merge_lora_into_base(self.language_model)
        try:
            return save_and_patch()
        finally:
            unmerge_lora_from_base(self.language_model)
            logger.info("LoRA: un-merged adapters; live training weights restored.")

    def scale_and_reduce_grad(self):
        self.language_model.scale_and_reduce_grad()

    def _build_mop_routing(self, image_grid_thw, seq_ctx):
        from .modeling_mop import MoPRouting
        modality_ids = getattr(seq_ctx, "mop_modality_ids", None)
        example_ids = getattr(seq_ctx, "mop_example_ids", None)
        if not self.mop_enabled or modality_ids is None or example_ids is None:
            return None
        spans = []
        offset = 0
        for i, (t, h, w) in enumerate(image_grid_thw.tolist()):
            length = t * h * w
            spans.append((int(modality_ids[i]), int(example_ids[i]), offset, length))
            offset += length
        num_examples = int(max(example_ids)) + 1
        return MoPRouting(token_spans=spans, num_examples=num_examples, num_modalities=len(self.mop_modalities))

    def extract_feature(self, pixel_values, grid_thws, mop_routing=None):
        out = self.vision_tower(pixel_values=pixel_values, grid_thws=grid_thws, mop_routing=mop_routing)
        if isinstance(out, tuple):
            image_features, (probe_features, disentangle_loss, param_touch) = out
        else:
            image_features, probe_features, disentangle_loss, param_touch = out, None, None, None
        vit_embeds = self.multi_modal_projector(image_features)
        return vit_embeds, probe_features, disentangle_loss, param_touch


    def forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: CELossContext | None = None,
    ) -> MoEModelOutputs:
        input_ids = seq_ctx.input_ids
        pixel_values = seq_ctx.pixel_values
        image_grid_thw = seq_ctx.image_grid_thw
        # NOTE image和video share pixel_values
        sequence_parallel_mesh = seq_ctx.sequence_parallel_mesh

        inputs_embeds = self.language_model.embed_tokens(input_ids)  # type: ignore

        mop_disentangle_loss = None
        mop_param_touch = None

        if pixel_values is not None and image_grid_thw is not None:

            # in-place op on custom-function outputs will spoil autograd
            inputs_embeds = inputs_embeds.clone()

            if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
                raise NotImplementedError("VideoChat3MoP does not support sequence parallel now!")

            mop_routing = self._build_mop_routing(image_grid_thw, seq_ctx)
            vit_embeds, probe_features, mop_disentangle_loss, mop_param_touch = self.extract_feature(
                pixel_values, image_grid_thw, mop_routing=mop_routing)

            B, N, C = inputs_embeds.shape
            inputs_embeds = inputs_embeds.reshape(B * N, C)
            input_ids = cast(torch.LongTensor, input_ids.reshape(B * N))
            selected = (input_ids == self.img_context_token_id) | (input_ids == self.video_context_token_id)

            try:
                inputs_embeds[selected] = inputs_embeds[selected] * 0.0 + vit_embeds.reshape(-1, C)
            except Exception as e:
                vit_embeds = vit_embeds.reshape(-1, C)
                print(
                    f"warning: {e}, inputs_embeds[selected].shape={inputs_embeds[selected].shape}, "
                    f"vit_embeds.shape={vit_embeds.shape}"
                )
                inputs_embeds[selected] = inputs_embeds[selected] * 0.0 + vit_embeds.sum() * 0

            # MoP: overwrite <probe> placeholder embeddings with projected probe features.
            if probe_features is not None and self.probe_token_id is not None:
                selected_probe = (input_ids == self.probe_token_id)
                n_probe = int(selected_probe.sum().item())
                assert n_probe == probe_features.shape[0], (
                    f"probe token count {n_probe} != probe feature count {probe_features.shape[0]}")
                inputs_embeds[selected_probe] = inputs_embeds[selected_probe] * 0.0 + probe_features.reshape(-1, C)

            inputs_embeds = inputs_embeds.reshape(B, N, C)
        else:
            # 构建假数据，考虑到 moe 特性，最好不要构建全 0 数据
            pixel_values_dump = torch.randn(4, 588, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            image_grid_thw = torch.tensor([[1, 2, 2]], device=inputs_embeds.device)
            if getattr(self.vision_tower, "mop_prober", None) is not None and self.mop_enabled:
                # No-video path: run the prober on the dummy tokens via a MINIMAL routing so the
                # vision-tower forward + prober cross-attn + finalize (incl. absent-modality
                # param_touch) execute the SAME collectives and build the SAME autograd graph as
                # the video path. This (a) keeps all ranks in lockstep so the engine's MoP-X
                # all_reduce is called uniformly, and (b) avoids touching prober params AFTER the
                # vision forward returns -- reshard_after_forward turns them back into DTensors, so
                # `0.0 * sum(p.sum())` + a local tensor raises "mixed torch.Tensor and DTensor".
                from .modeling_mop import MoPRouting
                dummy_routing = MoPRouting(token_spans=[(0, 0, 0, 4)], num_examples=1,
                                           num_modalities=len(self.mop_modalities))
                vit_embeds, probe_features, mop_disentangle_loss, mop_param_touch = self.extract_feature(
                    pixel_values_dump, image_grid_thw, mop_routing=dummy_routing)
                inputs_embeds = inputs_embeds + vit_embeds.sum() * 0.0 + probe_features.sum() * 0.0
            else:
                vit_embeds, _pf, _dl, _pt = self.extract_feature(pixel_values_dump, image_grid_thw)
                inputs_embeds = inputs_embeds + vit_embeds.sum() * 0.0
            inputs_embeds = inputs_embeds.clone()


        if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
            inputs_embeds = split_for_sequence_parallel(inputs_embeds, dim=1, sp_mesh=sequence_parallel_mesh)

        # NOTE: 一定不要原地覆盖，否则第二次 forward 会缺少数据
        lang_seq_ctx = SequenceContext(input_ids=None,
                                       cu_seq_lens_q=seq_ctx.cu_seq_lens_q,
                                       cu_seq_lens_k=seq_ctx.cu_seq_lens_k,
                                       max_length_q=seq_ctx.max_length_q,
                                       max_length_k=seq_ctx.max_length_k,
                                       position_ids=seq_ctx.position_ids,
                                       num_padding=seq_ctx.num_padding,
                                       sequence_parallel_mesh=seq_ctx.sequence_parallel_mesh,
                                       inputs_embeds=inputs_embeds)

        outputs = self.language_model(
            lang_seq_ctx,
            loss_ctx
        )
        # MoP-X: surface the disentanglement loss (weighted by lambda) + the absent-modality
        # param-touch so the train engine can fold them into the objective.
        if mop_disentangle_loss is not None:
            outputs["mop_disentangle_loss"] = self.config.probe_disentangle_weight * mop_disentangle_loss
            outputs["mop_disentangle_loss_raw"] = mop_disentangle_loss.detach()
        if mop_param_touch is not None:
            outputs["mop_param_touch"] = mop_param_touch
        return outputs

    @override
    def init_weights(self) -> None:
        self.vision_tower.init_weights()
        self.language_model.init_weights()
        self.multi_modal_projector.init_weights()
        if getattr(self.vision_tower, "mop_prober", None) is not None:
            self.vision_tower.mop_prober.init_weights()
