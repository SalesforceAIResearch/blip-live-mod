"""OVO-Timing annotations for direct RGB/depth streaming."""
import hashlib
import json
import os
import os.path as osp
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from .video_base import VideoBaseDataset

STREAMING_SYS = """You are a helpful assistant specializing in streaming video analysis.
You will receive input frame by frame, each labeled with absolute time intervals
in the exact format <Xs-Ys> (e.g., <0s-1s>). Follow these rules precisely:

1. Use </Silence> when:
   - No relevant event has started, OR
   - The current input is irrelevant to the given question.

2. Use </Standby> when:
   - An event is in progress but has not yet completed, OR
   - The current input is relevant but the question cannot yet be answered.

3. Use </Response> only when:
   - An event has fully concluded, OR
   - The available information is sufficient to fully answer the question.
   Provide a complete description at this point.

Do not provide partial answers or speculate beyond the given information.
Whenever you deliver an answer, begin with </Response>.
"""


class OVOTiming(VideoBaseDataset):
    TYPE = 'Video-Streaming'
    MODALITY = 'VIDEO'

    def __init__(self, dataset="OVO_Timing", fps=4., max_num_frames=128):
        self.streaming_fps = float(fps)
        self.max_num_frames = max_num_frames
        super().__init__(dataset, fps)

    @classmethod
    def supported_datasets(cls):
        return ['OVO_Timing']

    @staticmethod
    def _gt_timestamps(record: dict[str, Any]) -> list[float]:
        task = record['task']
        if task == 'CRR':
            return [float(record['clue_time'])]
        if task == 'REC':
            return [float(t) + 2.0 for t in record['start_times']]
        return [float(t) + 2.0 for t in record['start_time']]

    @staticmethod
    def _task_question(record: dict[str, Any]) -> str:
        task = record['task']
        if task == 'REC':
            return 'How many times does the event: {} happen?'.format(record['activity'])
        if task == 'SSR':
            return 'Describe the steps of {}'.format(
                re.sub(r'(?<!^)(?=[A-Z])', ' ', record['tutorial']).lower()
            )
        return str(record['question'])

    @staticmethod
    def _end_time(record: dict[str, Any]) -> float:
        info = record['test_info']
        return float(info[-1]['realtime'])

    @classmethod
    def _build_tsv(cls, json_path: str, tsv_path: str, root_dir: str) -> None:
        with open(json_path, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        rows = []
        index = 0
        for record in raw:
            task = record.get('task')
            if task not in ('REC', 'SSR', 'CRR'):
                continue
            sample_id = int(record.get('id', index))
            # Video files on disk are named by sample id, e.g. {id}.mp4 or {id}_{chunk}.mp4 (see _resolve_media_path).
            video_rel = f'{sample_id}.mp4'

            q = cls._task_question(record)
            gt_ts = cls._gt_timestamps(record)
            ask_t = record.get('ask_time')
            rows.append(
                dict(
                    index=index,
                    sample_id=sample_id,
                    task=task,
                    video=video_rel,
                    question=q,
                    answer=str(record.get('answer', '')),
                    gt_timestamp=json.dumps(gt_ts),
                    ask_time=ask_t if ask_t is not None else np.nan,
                    test_info=json.dumps(record['test_info']),
                    start_time=json.dumps(record['start_time']) if task == 'SSR' else '',
                    activity=str(record.get('activity', '')),
                    tutorial=str(record.get('tutorial', '')),
                    end_time=cls._end_time(record),
                )
            )
            index += 1

        pd.DataFrame(rows).to_csv(tsv_path, sep="\t", index=False)

    def prepare_dataset(self, dataset='OVO_Timing', root_dir=None, online_json=None):
        root_dir = root_dir if root_dir is not None else os.environ["OVOBENCH_ROOT"]
        json_path = online_json if online_json is not None else os.environ["OVOBENCH_ONLINE_JSON"]
        fingerprint = hashlib.sha256(Path(json_path).read_bytes()).hexdigest()[:16]
        tsv_path = osp.join(os.environ["LMUData"], f"ovo-timing-{fingerprint}.tsv")

        if not osp.isdir(root_dir):
            raise FileNotFoundError(
                f'OVO_Timing root directory not found: {root_dir}. Set OVOBENCH_ROOT.'
            )
        if not osp.isfile(json_path):
            raise FileNotFoundError(f'OVO_Timing online json not found: {json_path}')

        if not osp.exists(tsv_path):
            self._build_tsv(json_path, tsv_path, root_dir)
        return dict(root=root_dir, data_file=tsv_path)

    @staticmethod
    def _id_search_roots(root_dir: str, task: str) -> list[str]:
        """Dirs under OVOBench root where id-based videos may live (aligned with _candidate_media_paths)."""
        t = str(task).strip()
        roots = [root_dir]
        for sub in ('chunked_videos', t, osp.join(t, 'chunked_videos'), 'video', osp.join('video', 'chunked_videos')):
            roots.append(osp.join(root_dir, sub))
        seen: set[str] = set()
        out: list[str] = []
        for r in roots:
            if r not in seen:
                seen.add(r)
                out.append(r)
        return out

    @classmethod
    def _find_id_based_video_path(cls, root_dir: str, task: str, sample_id) -> str | None:
        """Resolve {id}.mp4, or if {id}_k.mp4 chunks exist, pick the file with the largest k."""
        if sample_id is None or (isinstance(sample_id, float) and pd.isna(sample_id)):
            return None
        sid = int(sample_id)
        prefix = f'{sid}_'
        best_path: str | None = None
        best_k = -1
        for base in cls._id_search_roots(root_dir, task):
            if not osp.isdir(base):
                continue
            try:
                names = os.listdir(base)
            except OSError:
                continue
            for name in names:
                stem, ext = osp.splitext(name)
                if ext.lower() != ".mp4":
                    continue
                if not stem.startswith(prefix):
                    continue
                suf = stem[len(prefix) :]
                if not suf.isdigit():
                    continue
                k = int(suf)
                path = osp.join(base, name)
                if osp.isfile(path) and k > best_k:
                    best_k = k
                    best_path = path
        if best_path is not None:
            return best_path
        for base in cls._id_search_roots(root_dir, task):
            path = osp.join(base, f"{sid}.mp4")
            if osp.isfile(path):
                return path
        return None

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        path = self._find_id_based_video_path(self.data_root, line['task'], line['sample_id'])
        if path is None:
            raise FileNotFoundError(f"No chunk for {line['sample_id']} in {self.data_root}")
        media = {'video_path': path, 'prebuilt_frames': False}

        task = str(line['task'])
        test_info = json.loads(line['test_info']) if isinstance(line['test_info'], str) else line['test_info']
        end_time = float(test_info[-1]['realtime'])
        start_time = 0.0 if task in ('REC', 'SSR') else float(line['ask_time'])

        meta = {
            **media,
            'streaming_fps': self.streaming_fps,
            'start_time': start_time,
            'end_time': end_time,
            'history_length': 5,
            'history_fps': 1,
            'proposal_update_duration': 9999,
            'max_num_frames': self.max_num_frames,
            'max_new_tokens': 128,
            'question': str(line['question']),
            'task': task,
            'sample_id': int(line['sample_id']) if not pd.isna(line.get('sample_id', np.nan)) else int(line['index']),
            'test_info': test_info,
            'gt_timestamp': json.loads(line['gt_timestamp'])
            if isinstance(line['gt_timestamp'], str)
            else list(line['gt_timestamp']),
        }
        return [
            dict(type='text', value=STREAMING_SYS, role='system'),
            dict(type='text', value='[OVOBench online streaming]', ovo_online_meta=meta),
        ]
