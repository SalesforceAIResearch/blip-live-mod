"""Native three-state streaming turns; all seven learned modality actions.

Only instruction text, pose time, video duration, and causal RGB/depth/gaze
images enter the model. No object-info labels, gold response, or onset times.
"""
from __future__ import annotations

from collections import deque
import hashlib

from .mm_probench_protocol import classify
from blip_live_mod import engine
from blip_live_mod.media import TimestampReader, resized


class BenchmarkModel:
    def __init__(self, checkpoint, kind, fixed, pixels=100352, max_rounds=32, temperature=.7):
        import torch
        from modality_selection.choices import TEXT_CHOICES
        from modality_selection.eval_policy import install_modality_constraint
        self.torch, self.kind, self.fixed = torch, kind, fixed
        self.pixels, self.max_rounds, self.temperature = pixels, max_rounds, temperature
        self.engine = engine.StreamEngine(checkpoint, device='cuda:0',
                                                        min_pixels=784, max_pixels=pixels)
        enabled = bool(getattr(self.engine.model.config, 'mop_enabled', False))
        if enabled != (kind != 'base'):
            raise ValueError('model kind and checkpoint MoP setting disagree')
        if kind == 'selector':
            install_modality_constraint(self.engine.model, self.engine.processor.tokenizer, TEXT_CHOICES)
        self.readers = {}
        # Capture raw (pre-temperature/warper) state-decision logits without
        # changing inference_fast's tensor-returning generate contract.
        original = self.engine.model.generate
        def capture(*args, **kwargs):
            output = original(*args, **kwargs, return_dict_in_generate=True, output_logits=True)
            length = kwargs['input_ids'].shape[-1]
            generated = output.sequences[0, length:]
            token_ids = self.engine.processor.tokenizer.encode('</', add_special_tokens=False)
            self.generation = dict(input_tokens=length, generated_tokens=len(generated),
                                   peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
            if len(token_ids) == 1 and len(generated) >= 2 and int(generated[0]) == token_ids[0]:
                labels = ('Response', 'Sil', 'Stand')
                ids = [self.engine.processor.tokenizer.encode(s, add_special_tokens=False)[0] for s in labels]
                logits = output.logits[1][0, ids].float()
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
                self.generation['state_decision_probabilities'] = dict(zip(('Response', 'Silence', 'Standby'), probs))
            return output.sequences
        self.engine.model.generate = capture

    def open(self, media_root, video):
        self.close()
        from pathlib import Path
        from modality_selection.choices import modalities_for
        needed = ('rgb', 'depth', 'gaze') if self.kind == 'selector' else modalities_for(self.fixed)
        for name in needed:
            folder = 'foveated' if name == 'gaze' else name
            self.readers[name] = TimestampReader(Path(media_root)/f'{folder}_videos'/Path(video).name)
        formats = {(r.count, r.fps) for r in self.readers.values()}
        if len(formats) != 1 or any(abs(r.fps-4) > 1e-6 for r in self.readers.values()):
            raise ValueError('unaligned benchmark streams')
        reader = next(iter(self.readers.values()))
        return reader.count/reader.fps

    def reset(self, instruction, first_second, system_suffix=''):
        seed = int.from_bytes(hashlib.sha256(instruction.encode()).digest()[:4], 'big')
        self.torch.manual_seed((20261016+seed) % 2**32)
        system = engine.SYSTEM + ('\n\n'+system_suffix if system_suffix else '')
        self.session = engine.StreamingSession(
            self.engine, system=system, question=instruction, question_time=first_second,
            max_rounds=self.max_rounds, global_question=False, max_tokens=96,
            temperature=self.temperature, top_p=1.0, top_k=20)
        self.counts, self.indices = deque(maxlen=self.max_rounds), deque(maxlen=self.max_rounds)
        self.next = 'rgb' if self.kind == 'selector' else self.fixed

    def observe(self, second, active):
        from modality_selection.choices import MODALITY_INDEX, canonical_text, modalities_for
        from modality_selection.eval_policy import MOD_VALUE, history_with_modality, publish_mop_routing
        fed = self.next
        modalities = modalities_for(fed)
        frames = [resized(self.readers[m].read(second+.5), self.pixels) for m in modalities]
        self.counts.append(len(frames))
        self.indices.append([MODALITY_INDEX[m] for m in modalities])
        publish_mop_routing(self.engine.model, self.engine.processor, list(self.counts),
                            [index for indices in self.indices for index in indices])
        raw = self.session.step(frames, round_idx=second, frame_max_pixels=self.pixels)
        emitted = None
        if active and self.kind == 'selector':
            match = MOD_VALUE.search(raw)
            if match:
                emitted = canonical_text(match.group(1))
            self.next = emitted or 'rgb'
            self.session._last_answer = history_with_modality(raw, self.next)
        if not active:
            if self.kind == 'selector':
                self.session._last_answer = history_with_modality(raw, self.next)
            return None
        return dict(second=second, time=second+.5, raw=raw, **classify(raw), fed=fed,
                    emitted=emitted, next=self.next, image_count=len(frames), **self.generation)

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers = {}
