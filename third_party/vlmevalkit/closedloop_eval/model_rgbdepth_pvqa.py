"""Three-choice PVQA policy; the historical seven-choice EGO adapter is unchanged."""
from modality_selection.eval_policy import RGB_DEPTH_CHOICES, install_modality_constraint
from modality_selection.choices import modalities_for
from vlmeval.vlm.videochat3_proactivevqa.model import VideoChat3ProactiveVQA
from model_closedloop import VideoChat3ProactiveVQAClosedLoop


class VideoChat3RGBDepthPVQA(VideoChat3ProactiveVQAClosedLoop):
    def __init__(self, **kwargs):
        VideoChat3ProactiveVQA.__init__(self, modalities=['rgb', 'depth'], **kwargs)
        self._combo = {choice: list(modalities_for(choice)) for choice in RGB_DEPTH_CHOICES}
        self._pos = self._idx = {'rgb': 0, 'depth': 1}
        self._n_parse_fail = self._n_repaired = self._n_rounds = 0
        install_modality_constraint(self._engine.model, self._engine.processor.tokenizer)
        print(f'[RGBDepthPVQA] legal choices={RGB_DEPTH_CHOICES}', flush=True)
