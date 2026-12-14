from .ovo_timing import OVOTiming
from .proactive_videoqa import ProactiveVideoQA

SUPPORTED_DATASETS = list(ProactiveVideoQA.supported_datasets()) + list(OVOTiming.supported_datasets())


def DATASET_TYPE(name):
    for dataset in (ProactiveVideoQA, OVOTiming):
        if name in dataset.supported_datasets():
            return dataset.TYPE
    raise ValueError(f"Unknown video benchmark {name}")
