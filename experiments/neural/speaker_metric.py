"""Learn an embedding by classifying each training person's clips against other people."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from temporal_attention import LABELS, from_baseband

ITERATIONS = 650


def describe(x):
    """Multi-scale phase summaries of the physical-time and motion-time trajectories."""
    x = np.asarray(x, dtype='f4')
    pieces = [x.reshape(len(x), x.shape[1], 8, 6).mean(-1)]
    nrm = (x - x.mean(-1, keepdims=True)) / np.maximum(x.std(-1, keepdims=True), .30)
    pieces.append(nrm.reshape(len(x), x.shape[1], 8, 6).mean(-1))
    pieces.append(np.quantile(x, (.10, .4, .75, .92), axis=-1).transpose(1, 2, 0))
    for lag in (1, 4, 8):
        change = np.abs(np.roll(x, lag, axis=-1) - x)
        change[..., :lag] = 0.
        pieces.append(change.reshape(len(x), x.shape[1], 4, 12).mean(-1))
    return np.concatenate([a.reshape(len(x), -1) for a in pieces], axis=1).astype('f4')


class MetricEncoder(nn.Module):
    def __init__(self, n=3360):
        super().__init__()
        self.register_buffer('center', torch.zeros(1, n))
        self.register_buffer('scale', torch.ones(1, n))
        self.encoder = nn.Sequential(nn.Dropout(.23), nn.Linear(n, 96), nn.LayerNorm(96), nn.GELU(),
                                     nn.Dropout(.24), nn.Linear(96, 48))
        self.direct = nn.Linear(48, 8, bias=False)

    def forward(self, x):
        x = ((x - self.center) / self.scale).clamp(-5., 5.)
        return F.normalize(self.encoder(x), dim=-1)


def similarities(points, centers):
    # Compare each query against separate class means from each support speaker.
    return torch.einsum('...e,ske->...sk', points, centers)


def train_metric(x, y, people, fold, threads=1):
    torch.set_num_threads(threads)
    seed = 59732 + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = torch.as_tensor(x, dtype=torch.float32)
    subjects = sorted(set(people))
    ns = len(subjects)
    y = np.asarray(y)
    pools = [[np.flatnonzero((people == s) & (y == j)) for j in range(8)] for s in subjects]
    if any(len(p) == 0 for row in pools for p in row):
        raise ValueError('Each training participant must supply clips for all included labels.')
    model = MetricEncoder(x.shape[1])
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.10))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0009, weight_decay=.045)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, ITERATIONS, eta_min=.00006)
    # Each balanced episode comprises examples for every training person and label.
    mask = torch.eye(ns, dtype=torch.bool)[:, None, None, :, None]
    labs = torch.arange(8)[None, :, None].expand(ns, -1, 4).reshape(-1)
    for _ in range(ITERATIONS):
        ids = np.stack([[rng.choice(p, 4, replace=False) for p in row] for row in pools])
        z = model(x[ids])
        sites = F.normalize(z.mean(dim=2), dim=-1)
        score = 10. * similarities(z, sites)
        # A query never votes using templates from its own participant.
        scores = torch.logsumexp(score.masked_fill(mask, -torch.inf), dim=-2).reshape(-1, 8)
        direct = 7. * F.linear(z, F.normalize(model.direct.weight, dim=-1)).reshape(-1, 8)
        word = labs < 4
        loss = F.cross_entropy(scores, labs, label_smoothing=.055)
        loss += .32 * F.cross_entropy(scores[word, :4], labs[word], label_smoothing=.055)
        loss += .20 * F.cross_entropy(direct, labs, label_smoothing=.055)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
        scheduler.step()
    model.eval()
    with torch.inference_mode():
        z = model(x)
        prototypes = torch.stack([torch.stack([z[p].mean(0) for p in row]) for row in pools])
        prototypes = F.normalize(prototypes, dim=-1)
    return model, prototypes


@torch.inference_mode()
def predict_metric(model, prototypes, x):
    model.eval()
    p = []
    for batch in torch.as_tensor(x, dtype=torch.float32).split(128):
        z = model(batch)
        raw = torch.logsumexp(9. * similarities(z, prototypes), dim=-2)
        p.append(raw.softmax(-1).numpy())
    return np.concatenate(p)


def load_metric(path):
    blob = torch.load(path, map_location='cpu', weights_only=True)
    if tuple(blob['labels']) != LABELS:
        raise ValueError('Unrecognized class labels.')
    net = MetricEncoder(blob['input_size'])
    net.load_state_dict(blob['model'])
    return net.eval(), blob['prototypes']


def score_baseband(model, prototypes, bb):
    return predict_metric(model, prototypes, describe(from_baseband(bb)))
