"""Four-frame streaming decisions for OVO-Timing with fixed or predicted inputs."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import cv2
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from modality_selection.choices import canonical_text, modalities_for
from modality_selection.eval_policy import (
    MOD_VALUE, RGB_DEPTH_CHOICES, history_with_modality, install_modality_constraint,
    publish_mop_routing, selection_from, strip_modality,
)
from .inference_fast import StreamingSession
from .final_recipes import system_instruction
from .ssr_grammar import SSRGrammar
from .ssr_tracker import Tracker, parse_observation
from .utils import _VideoChat3InferenceFastEngine, extract_ovo_online_meta, smart_video_resize



class TimestampReader:
    """Read the requested source index, preserving repeated/clamped endpoints."""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        if not self.cap.isOpened():
            raise ValueError(f'cannot open video: {path}')
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if abs(self.fps - 4) > 1e-6 or self.count < 1:
            self.close()
            raise ValueError(f'expected a readable 4-fps stream: {path}')
        self.index = -1
        self.last = None
        self.clamps = 0

    def read(self, time):
        wanted = int(time * self.fps)
        if wanted >= self.count:
            self.clamps += 1
        wanted = min(max(wanted, 0), self.count - 1)
        if wanted == self.index:
            return self.last.copy()
        if wanted != self.index + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, wanted)
        ok, frame = self.cap.read()
        if not ok:
            raise ValueError(f'cannot decode frame {wanted}')
        self.index = wanted
        self.last = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return self.last.copy()

    def close(self):
        self.cap.release()


class RGBDepthSession(StreamingSession):
    """Retain a temporal-frame budget even when each timestamp has two images."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.modality_indices = [0]
        self.routing_by_round = {}
        self.memory_by_round = {}
        self.tracker_by_round = {}
        self.max_temporal_frames_seen = self.max_images_seen = 0

    def _user_content_multi(self, round_idx, time_secs):
        parts = []
        previous = None
        for span in time_secs:
            if span != previous:
                parts.append(f'<{span[0]:.3f}s-{span[1]:.3f}s>\n<image>')
            else:
                parts[-1] += '\n<image>'
            previous = span
        memory = self.memory_by_round.get(round_idx, ())
        prefix = '\n'.join(f'Last response at {time:.2f}s: {body}' for time, body in memory)
        tracker = self.tracker_by_round.get(round_idx)
        if tracker:
            prefix = (prefix + '\n' if prefix else '') + tracker
        content = (prefix + '\nCurrent observation:\n' if prefix else '') + '\n'.join(parts)
        if tracker:
            content += ('\nDecide for these newest frames. Output one native decision tag, then '
                        'OBS: action=...; state=... . For </Response> also output ANSWER: ... . '
                        'Finish with <mod>rgb</mod>, <mod>depth</mod>, or <mod>rgb+depth</mod>.')
        return content

    def _trim_sliding_window(self):
        # Let the validated parent remove whole user/assistant pairs, but give
        # it an image budget computed from the desired temporal-frame window.
        temporal_counts = [len(set(turn['time_secs'])) for turn in self._turn_meta]
        remaining = sum(temporal_counts)
        drop = 0
        while remaining > self.max_num_frames and drop < len(temporal_counts) - 1:
            remaining -= temporal_counts[drop]
            drop += 1
        original_budget = self.max_num_frames
        self.max_num_frames = sum(self._turn_image_counts[drop:])
        try:
            super()._trim_sliding_window()
        finally:
            self.max_num_frames = original_budget

    def _append_turn_batch(self, frames, time_secs, round_idx):
        temporal_count = len(set(time_secs))
        n = len(self.modality_indices)
        if len(frames) != temporal_count * n:
            raise ValueError('images/timestamps/modality identities disagree')
        self.routing_by_round[round_idx] = ([n] * temporal_count,
                                          self.modality_indices * temporal_count)
        super()._append_turn_batch(frames, time_secs, round_idx)
        retained = {turn['round_idx'] for turn in self._turn_meta}
        self.routing_by_round = {k: v for k, v in self.routing_by_round.items() if k in retained}
        self.memory_by_round = {k: v for k, v in self.memory_by_round.items() if k in retained}
        self.tracker_by_round = {k: v for k, v in self.tracker_by_round.items() if k in retained}
        counts, indices = [], []
        for turn in self._turn_meta:
            ns, mids = self.routing_by_round[turn['round_idx']]
            counts.extend(ns)
            indices.extend(mids)
        if sum(counts) != len(self._data['images']):
            raise ValueError('window trimming desynchronized MoP image routing')
        publish_mop_routing(self.engine.model, self.engine.processor, counts, indices)
        self.max_temporal_frames_seen = max(self.max_temporal_frames_seen, len(counts))
        self.max_images_seen = max(self.max_images_seen, len(self._data['images']))


class RGBDepthEngine(_VideoChat3InferenceFastEngine):
    def __init__(self, vlm, tracker_grammar=False):
        super().__init__(vlm)
        self.selector = vlm.select_modalities
        self.top_p, self.top_k = vlm.top_p, vlm.top_k
        self.tracker_grammar = tracker_grammar

    def infer(self, data, max_tokens=128, temperature=0.0):
        if not self.selector:
            return super().infer(data, max_tokens=max_tokens, temperature=temperature)
        chat = self._to_chat_messages(data['messages'], data['images'])
        inputs = self.processor.apply_chat_template(
            chat, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors='pt',
        ).to(self.device)
        kwargs = dict(max_new_tokens=max_tokens, do_sample=temperature > 0, use_cache=True,
                      pad_token_id=self.processor.tokenizer.pad_token_id or self.processor.tokenizer.eos_token_id)
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=self.top_p, top_k=self.top_k)
        if self.tracker_grammar:
            kwargs['logits_processor'] = [SSRGrammar(self.processor.tokenizer, inputs['input_ids'].shape[-1])]
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        raw = self.processor.batch_decode(output[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=False)[0]
        for token in ('<|im_end|>', '<|endoftext|>'):
            raw = raw.replace(token, '')
        return raw.strip()


class VideoChat3OVOTimingRGBDepth:
    session_class = RGBDepthSession
    online_backend = 'rgbdepth_streaming_session'

    def __init__(self, model_path, rgb_root, depth_root, select_modalities=False,
                 modalities=None, inference_recipes=None, temperature=.7, top_p=.8,
                 top_k=20, encode_frame_size=(224,224), encode_frame_size_standby=(448,448),
                 standby_high_res_frames=3):
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype='auto', device_map='auto',
            attn_implementation='flash_attention_2', trust_remote_code=True).eval()
        self.top_p, self.top_k, self.temperature = top_p, top_k, temperature
        self.standby_high_res_frames = standby_high_res_frames
        self.max_pixels_online_v2 = encode_frame_size[0] * encode_frame_size[1]
        self.max_pixels_online_v2_standby = encode_frame_size_standby[0] * encode_frame_size_standby[1]
        self.inference_recipes = inference_recipes or {}
        self.select_modalities = bool(select_modalities)
        fixed = '+'.join(modalities or ['rgb'])
        self.fixed_choice = canonical_text(fixed)
        if self.fixed_choice not in RGB_DEPTH_CHOICES:
            raise ValueError(f'unavailable fixed modality: {fixed}')
        self.rgb_root, self.depth_root = Path(rgb_root), Path(depth_root)
        if self.select_modalities:
            if not getattr(self.model.config, 'mop_enabled', False):
                raise ValueError('learned selection requires a MoP selector checkpoint')
            install_modality_constraint(self.model, self.processor.tokenizer)

    @torch.inference_mode()
    def generate(self, message):
        meta = extract_ovo_online_meta(message)
        if meta is None or not meta.get('video_path'):
            raise ValueError('RGB/depth OVO requires direct_streaming=True dataset prompts')
        fps = float(meta['streaming_fps'])
        if fps != 4:
            raise ValueError('this OVO recipe requires four temporal frames per second')
        name = Path(meta['video_path']).name
        available = ['rgb', 'depth'] if self.select_modalities else list(modalities_for(self.fixed_choice))
        readers = {mod: TimestampReader((self.rgb_root if mod == 'rgb' else self.depth_root) / name)
                   for mod in available}
        system = next((m['value'] for m in message if m.get('role') == 'system'), None)
        settings = self.inference_recipes.get(str(meta['task']))
        if self.inference_recipes and settings is None:
            raise ValueError(f'no OVO recipe for task {meta["task"]}')
        if settings:
            system = system_instruction(system or '', str(meta['task']), settings)
        engine = RGBDepthEngine(self, tracker_grammar=bool(settings and settings['tracker']))
        session = self.session_class(engine=engine, system=system, question=str(meta['question']),
                                     max_num_frames=int(settings['window_frames'] if settings else meta['max_num_frames']),
                                     global_question=True, max_tokens=int(meta['max_new_tokens']),
                                     temperature=settings['temperature'] if settings else self.temperature)
        start, end = float(meta['start_time']), float(meta['end_time'])
        n_frames = round((end - start) * fps) + 1
        choice = 'rgb' if self.select_modalities else self.fixed_choice
        detections, steps = [], []
        fed, emitted, history = [], [], []
        responses = []
        tracker = (Tracker(settings['observed_reference'], settings['confirmations'])
                   if settings and settings['tracker'] else None)
        standby_remaining = 0
        try:
            for offset in range(0, n_frames, 4):
                frames, spans = [], []
                mods = list(modalities_for(choice))
                for k in range(offset, min(offset + 4, n_frames)):
                    time = start + k / fps
                    high = standby_remaining > 0
                    if high:
                        standby_remaining -= 1
                    for mod in mods:
                        frame = readers[mod].read(time)
                        width, height = frame.size
                        h, w = smart_video_resize(1, height, width, frame_min_pixels=28 * 28,
                                                 frame_max_pixels=self.max_pixels_online_v2_standby if high else self.max_pixels_online_v2,
                                                 force_resize=True)
                        frames.append(frame.resize((w, h)))
                        spans.append((time, time + 1 / fps))
                session.modality_indices = [0 if mod == 'rgb' else 1 for mod in mods]
                fed.append(choice)
                if settings and settings['memory_k']:
                    session.memory_by_round[offset // 4] = tuple(responses[-settings['memory_k']:])
                if tracker:
                    session.tracker_by_round[offset // 4] = tracker.prompt()
                raw = session.step_frames(frames, spans, offset // 4) or ''
                selected = selection_from(raw) if self.select_modalities else None
                emitted.append(selected)
                following = (selected or 'rgb') if self.select_modalities else self.fixed_choice
                clean = strip_modality(raw)
                window_end = spans[-1][1]
                if tracker:
                    parsed = parse_observation(clean)
                    outcome = tracker.decide(parsed, window_end)
                    if parsed and parsed['native'] == '</Standby>':
                        standby_remaining = self.standby_high_res_frames
                    session._last_answer = history_with_modality(clean, following)
                    history.append(following)
                    if outcome['emit']:
                        body = outcome['emit']
                        detections.append({'time': window_end, 'response': body})
                        responses.append((window_end, body[:160].replace('\n', ' ')))
                    if settings['record_rounds']:
                        steps.append({'curr_time': spans[-1][0], 'window_end': window_end,
                                      'raw': raw, 'observation': parsed, 'reference': outcome['before'],
                                      'pending_after': tracker.pending.copy() if tracker.pending else None,
                                      'accepted_after': tracker.accepted,
                                      'episode': (outcome.get('candidate') or {}).get('episode'),
                                      'support_count': (outcome.get('candidate') or {}).get('support'),
                                      'first_supported': (outcome.get('candidate') or {}).get('first_supported'),
                                      'native_decision': parsed['native'] if parsed else None,
                                      'final_decision': '</Response>' if outcome['emit'] else '</Silence>',
                                      'reason': outcome['reason'], 'emitted_response': outcome['emit'],
                                      'emitted_at': outcome.get('emitted_at'), 'fed': choice, 'next': following,
                                      'resolution_high': high, 'context_images': len(session._data['images']),
                                      'context_temporal_frames': sum(len(set(turn['time_secs']))
                                                                     for turn in session._turn_meta)})
                    choice = following
                    continue
                if self.select_modalities or MOD_VALUE.search(raw):
                    session._last_answer = history_with_modality(raw, following)
                history.append(following)
                if '</Response>' in clean:
                    body = clean.split('</Response>', 1)[-1].strip()
                    body = re.sub(r'^[^\w\u4e00-\u9fff]*', '', body)
                    if body:
                        detections.append({'time': window_end, 'response': body})
                        responses.append((window_end, body[:160].replace('\n', ' ')))
                if '</Standby>' in clean:
                    standby_remaining = self.standby_high_res_frames
                if settings and settings['record_rounds']:
                    steps.append({'curr_time': spans[-1][0], 'window_end': window_end, 'raw': raw,
                                  'fed': choice, 'next': following})
                choice = following
            trace = {'sample_id': meta['sample_id'], 'task': meta['task'], 'fed': fed,
                     'emitted': emitted, 'history_mod': history,
                     'max_temporal_frames_seen': session.max_temporal_frames_seen,
                     'max_images_seen': session.max_images_seen,
                     'depth_endpoint_clamps': readers['depth'].clamps if 'depth' in readers else 0,
                     **({'recipe': settings['name']} if settings else {})}
            self.last_trace = trace
            return json.dumps({'sample_id': meta['sample_id'], 'task': meta['task'],
                               'gt_timestamp': meta['gt_timestamp'], 'checked_detections': detections,
                               'detections': [d['time'] for d in detections], 'streaming_fps': fps,
                               'n_stream_steps': n_frames, 'video_path': str(self.rgb_root / name),
                               'online_backend': self.online_backend, 'trace': trace,
                               **({'per_step': steps} if settings and settings['record_rounds'] else {})})
        finally:
            for reader in readers.values():
                reader.close()
            session.reset()
