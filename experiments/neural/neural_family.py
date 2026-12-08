"""Load and run the development-selected neural family on a trial or prebaked Doppler tensors."""
from pathlib import Path

import numpy as np
import torch

from temporal_attention import LABELS, PatchEncoder, features, from_baseband, predict
from speaker_metric import MetricEncoder, describe, predict_metric


class NeuralFamily:
    def __init__(self, checkpoint):
        state = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
        if tuple(state['labels']) != LABELS:
            raise ValueError('Checkpoint vocabulary differs from the eight-label demo.')
        self.models = []
        for member in state['members']:
            if member['kind'] == 'attention':
                model = PatchEncoder()
            elif member['kind'] == 'metric':
                model = MetricEncoder(member['input_size'])
            else:
                raise ValueError(f"Unknown neural family {member['kind']}")
            model.load_state_dict(member['model'])
            self.models.append((member['kind'], member['weight'], model.eval(), member.get('prototypes')))
        if not np.isclose(sum(w for _, w, _, _ in self.models), 1.):
            raise ValueError('Neural mixture weights must sum to one.')

    def predict_features(self, x):
        probs = np.zeros((len(x), len(LABELS)), dtype='f8')
        metric_inputs = None
        for kind, weight, model, prototypes in self.models:
            if kind == 'metric':
                if metric_inputs is None:
                    metric_inputs = describe(x)
                pred = predict_metric(model, prototypes, metric_inputs)
            else:
                pred = predict(model, x)
            probs += weight * pred
        return probs

    def predict_projections(self, image, directional):
        return self.predict_features(features(image, directional))

    def predict_windows(self, bb):
        bb = np.asarray(bb)
        if bb.ndim == 2:
            bb = bb[None]
        return self.predict_features(from_baseband(bb))
