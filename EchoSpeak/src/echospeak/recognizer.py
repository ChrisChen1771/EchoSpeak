"""Model families evaluated on 3-second EchoSpeak recordings."""
from pathlib import Path

import numpy as np

from .config import Config
from .train import Bundle, fit_member, predict_member


FAMILIES = {
    'trajectory': ('svm1', 'svm8', 'svm32', 'trees'),
    'shape': ('shape2', 'shape8', 'logistic'),
    'spatial': ('spatial2', 'spatial8', 'hist'),
    'doppler': ('spectral_svm', 'motion_svm', 'motion_svm_wide', 'motion_forest', 'motion_kernel'),
    'recurrence': ('return25','return50','return100'),
    'image': ('image','image_fine','image_smooth','hierarchical'),
    'neural': ('temporal', 'directional'),
    'image_cnn': ('image_cnn',),
    'upstream': ('echonet8',),
}


def family_of(name):
    for family, names in FAMILIES.items():
        if name in names:
            return family
    raise ValueError(f'Unknown recognizer {name!r}')


def transform(name, batch):
    family = family_of(name)
    if family == 'upstream':
        return batch
    if family == 'image_cnn':
        from .image_cnn import features
        return features(batch)
    if family == 'neural':
        from .temporal_cnn import features
        return features(batch, directional=(name == 'directional'))
    if family == 'image':
        from .image_classifier import encode
        return encode(batch)
    if family == 'recurrence':
        from .recurrence import features
    elif family == 'trajectory':
        from .trajectory import features
    elif family == 'shape':
        from .shape_kernel import features
    elif family == 'spatial':
        from .spatial import features
    else:
        from .doppler_summary import build_features as features
    return np.stack([features(bb) for bb in batch])


def train_estimator(name, x, y, rows, fold=0):
    family = family_of(name)
    if family == 'upstream':
        cfg = Config()
        cfg.train.epochs = 8
        cfg.train.device = 'cpu'
        bb = {r.clip: v for r,v in zip(rows,x)}
        return fit_member(cfg, list(rows), bb)
    if family == 'image_cnn':
        from .image_cnn import fit_features, SEED
        return fit_features(x, y, seed=SEED+fold)
    if family == 'neural':
        from .temporal_cnn import fit_features
        return fit_features(x, y, seed=(107 if name=='directional' else 7)+fold, epochs=20 if name=='directional' else 24)
    if family == 'image':
        from .image_classifier import ImageClassifier
        return ImageClassifier(name, seed=396+fold).fit(x,y)
    if family == 'recurrence':
        from .recurrence import classifier
    elif family == 'trajectory':
        from .trajectory import classifier
    elif family == 'shape':
        from .shape_kernel import classifier
    elif family == 'spatial':
        from .spatial import classifier
    else:
        from .doppler_summary import make_model as classifier
    model = classifier(name)
    return model.fit(x,y)


def probabilities(name, model, x):
    family = family_of(name)
    if family == 'image_cnn':
        from .image_cnn import predict_features
        return predict_features(model,x)
    if family == 'neural':
        from .temporal_cnn import predict_features
        return predict_features(model,x)
    if family == 'upstream':
        from .data import Clip
        cfg = Config()
        rows = [Clip(str(i),'','','',cfg.classes[0]) for i in range(len(x))]
        bb = {r.clip: v for r,v in zip(rows,x)}
        return predict_member(model,cfg,rows,bb)
    return model.predict_proba(x)


class MotionBundle:
    """Deployable classifier sharing the legacy predict, test and live interfaces."""

    version = 1

    def __init__(self, members, threshold):
        self.members = members
        if not members:
            raise ValueError('At least one trained model is required')
        self.cfg = Config()
        self.cfg.data.window_s = 3.
        self.cfg.data.eval_offset_s = 0.
        self.cfg.data.edge_margin_s = 0.
        self.cfg.train.tta_shifts_s = [0.]
        self.cfg.gate.threshold = float(threshold)
        self.gate = self.cfg.gate
        self.classes = self.cfg.classes
        self.n_commands = len(self.cfg.data.commands)

    def predict_windows(self, bb):
        bb = np.asarray(bb)
        if bb.ndim == 2:
            bb = bb[None]
        if bb.ndim != 3 or bb.shape[1:] != (8,1500):
            raise ValueError('Model expects 3-second windows at 500 Hz on eight carriers')
        if not len(bb):
            return np.empty((0,len(self.classes)), dtype='float32')
        predictions = []
        for name, model in self.members:
            x = transform(name, bb)
            predictions.append(probabilities(name, model, x))
        return np.mean(predictions, axis=0)

    def predict_clips(self, clips, basebands, tta=True):
        return self.predict_windows(np.stack([basebands[r.clip] for r in clips]))

    def save(self, path):
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(dict(version=self.version, members=self.members, threshold=self.gate.threshold),
                    path, compress=3)

    @classmethod
    def load(cls, path):
        import joblib
        data = joblib.load(path)
        if data.get('version') != cls.version:
            raise ValueError('Unsupported motion model format')
        return cls(data['members'],data['threshold'])


def load_recognizer(path):
    """Load the local fitted bundle supplied by this project."""
    if Path(path).suffix == '.joblib':
        return MotionBundle.load(path)
    return Bundle.load(path)
