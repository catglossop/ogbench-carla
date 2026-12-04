"""CPU checks for LL padding isolation and candidate order, without checkpoints."""
from types import SimpleNamespace

import numpy as np
import torch

from vlas.simlingo_model import _SimLingoModel


def test_ll_groups_equal_lengths_and_restores_candidate_order():
    groups = []
    def labels(prompts, patches):
        lengths = [len(p) for p in prompts]
        return SimpleNamespace(prompts=prompts, phrase_valid=torch.tensor([
            [True] * n + [False] * (max(lengths)-n) for n in lengths]))
    class Model:
        model_type = 'll'
        def __call__(self, inputs):
            prompts = inputs.prompts
            assert len({len(p) for p in prompts}) == 1
            groups.append(prompts)
            values = torch.tensor([ord(p[0]) for p in prompts])[:, None, None].expand(-1, 10, 2)
            return values, values + 1, []
    actor = SimpleNamespace(model=Model(), pixel_tiles=lambda image: torch.zeros(2, 3, 4, 4),
                            question_label=labels, driving_input=lambda tiles, label: label)
    (speed, route, _), overflow = _SimLingoModel.generate_batch(actor, np.zeros((4, 4, 3)), ['aaa', 'b', 'ccc', 'dd'])
    assert groups == [['aaa', 'ccc'], ['b'], ['dd']]
    assert speed[:, 0, 0].tolist() == [97, 98, 99, 100]
    assert torch.equal(route, speed + 1)
    assert overflow is None
