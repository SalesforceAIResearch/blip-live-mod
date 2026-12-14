"""PAUC on saved ProactiveVideoQA judge scores (upstream metric)."""
import numpy as np


def _area_under_line_ratio(points, max_x, max_y, omega=0.5, start_score=0.5):
    """Area enclosed between the step-function polyline and x-axis, normalised."""
    if not len(points):
        return 0.0
    points = sorted(points, key=lambda p: p[0])
    points = [(x * (1 - omega), y) for x, y in points]
    points.append([max_x, points[-1][1]])
    prev_y, prev_x, area = start_score, 0, 0.0
    max_area = max_x * max_y
    for x1, y1 in points:
        area += (x1 - prev_x) * prev_y
        prev_x, prev_y = x1, y1
    return area / max_area if max_area > 0 else 0.0


def _stat_metric(scored_examples, omega=0.5, max_score=2, start_score=0.5):
    """Compute mean PAUC across all turns in scored_examples."""
    auc_list = []
    for example in scored_examples:
        for turn in example['answer']:
            judge_scores = turn.get('judge_scores', {})
            if not len(judge_scores):
                auc_list.append(start_score / max_score)
                continue
            points = [
                [float(k) - turn['reply_timespan'][0], v]
                for k, v in judge_scores.items()
            ]
            max_x = turn['reply_timespan'][1] - turn['reply_timespan'][0]
            auc_list.append(
                _area_under_line_ratio(points, max_x, max_score, omega, start_score)
            )
    if not auc_list:
        return {'mean_auc': 0.0, 'num_videos': 0, 'num_turns': 0}
    return {
        'mean_auc': float(np.mean(auc_list)),
        'num_videos': len(scored_examples),
        'num_turns': len(auc_list),
    }
