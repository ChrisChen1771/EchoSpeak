"""Eight-label patch-attention classifier for ultrasonic movement sequences."""
import copy
import math

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

LABELS = ('BACK', 'BANANA', 'GO', 'STOP', 'REST', 'CHEWING', 'YAWNING', 'TALKING')
EPOCHS = 80
SNAPSHOTS = (16, 40, 80)
SEED = 32871


def interpolate(values, position):
    position = position.clip(0, values.shape[-1] - 1)
    left = np.floor(position).astype(int)
    right = np.minimum(left + 1, values.shape[-1] - 1)
    weight = (position - left).astype('f4')
    if position.ndim == 1:
        return (1. - weight) * values[..., left] + weight * values[..., right]
    left = left[:, None, :]
    right = right[:, None, :]
    weight = weight[:, None, :]
    return (1. - weight) * np.take_along_axis(values, left, axis=-1) + weight * np.take_along_axis(values, right, axis=-1)


def features(image, trajectory):
    """Combine physical-time trajectories and clip-local motion-time trajectories."""
    image = np.ascontiguousarray(image, dtype='f4')
    trajectory = np.ascontiguousarray(trajectory, dtype='f4')
    if image.shape[1:] != (8, 12, 38) or trajectory.shape != (len(image), 51, 48):
        raise ValueError('Expected signed Doppler images [N,8,12,38] and trajectories [N,51,48].')
    avg = .5 * (image[:, ::2] + image[:, 1::2])
    # Preserve sign information but give the model a separate sign-invariant input.
    signed = .5 * (image[:, ::2] - image[:, 1::2])
    spectral = np.concatenate([avg, signed[:, :1]], axis=1)
    spectral = spectral.reshape(len(image), 5, 4, 3, 38).mean(3).reshape(len(image), 20, 38)
    t_image = np.arange(495, 1421, 25) / 500.
    t_target = np.arange(94, 286, 4) / 100.
    position = np.interp(t_target, t_image, np.arange(38))
    spectral = interpolate(spectral, position)
    chronological = np.concatenate([trajectory, spectral], axis=1)
    # Use postcue activity above the clip's own quiet level to align different
    # articulation speeds. A uniform floor reserves resolution for holding still.
    trace = ndimage.gaussian_filter1d(spectral[:, :4].mean(1), 1.5, axis=-1)
    trace = np.maximum(trace - np.quantile(trace, .15, axis=1, keepdims=True), 0.)
    mass = .30 + trace / np.maximum(.35, trace.mean(axis=1, keepdims=True))
    cum = (mass.cumsum(axis=-1) - .5 * mass) / mass.sum(axis=-1, keepdims=True)
    time = np.linspace(.5 / 48, 1. - .5 / 48, 48)
    inverse = np.stack([np.interp(time, row, np.arange(48)) for row in cum]).astype('f4')
    aligned_channels = np.concatenate([trajectory[:, 1:32:2], trajectory[:, 32:41], spectral[:, :8]], axis=1)
    aligned = interpolate(aligned_channels, inverse)
    displacement = 5. * (inverse[:, None, :] / 47. - time[None, None, :])
    return np.ascontiguousarray(np.concatenate([chronological, aligned, displacement], axis=1), dtype='f4')


def from_baseband(bb):
    from echospeak.image_cnn import features as image
    from echospeak.temporal_cnn import features as trajectory
    return features(image(bb), trajectory(bb, directional=True))


class PatchEncoder(nn.Module):
    """A local patch projection followed by attention over articulation phases."""
    def __init__(self, channels=105, width=64):
        super().__init__()
        self.register_buffer('center', torch.zeros(1, channels, 1))
        self.register_buffer('scale', torch.ones(1, channels, 1))
        self.project = nn.Conv1d(channels, width, 5, padding=2, stride=2)
        self.local = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                   nn.GELU(), nn.Dropout(.12), nn.Linear(width * 2, width))
        self.depthwise = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.position = nn.Parameter(torch.zeros(1, 24, width))
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.poolscore = nn.Linear(width, 3)
        self.summary = nn.Sequential(nn.LayerNorm(width * 8), nn.Dropout(.26),
                                     nn.Linear(width * 8, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.24))
        self.label = nn.Linear(96, 8)
        self.group = nn.Linear(96, 2)
        self.word = nn.Linear(96, 4)
        nn.init.normal_(self.position, std=.03)

    def forward(self, x):
        x = self.project(x).transpose(1, 2) + self.position
        x = x + self.local(self.depthwise(x.transpose(1, 2)).transpose(1, 2))
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, t, 3, 4, c // 4).permute(2, 0, 3, 1, 4).unbind(0)
        attention = ((q @ k.transpose(-1, -2)) / math.sqrt(c // 4)).softmax(-1)
        x = x + self.out((attention @ v).transpose(1, 2).reshape(b, t, c))
        local = F.adaptive_avg_pool1d(x.transpose(1, 2), 4).transpose(1, 2)
        salience = self.poolscore(x).transpose(1, 2).softmax(dim=-1)
        summary = torch.cat([local, salience @ x, x.amax(1, keepdim=True)], 1)
        z = self.summary(summary.flatten(1))
        return self.label(z), self.group(z), self.word(z)

    def normalize(self, x):
        return ((x - self.center) / self.scale).clamp(-5., 5.)


def warp(x, positions):
    b, c, t = x.shape
    positions = positions.clamp(0., t - 1)
    left = positions.long()
    right = (left + 1).clamp(max=t - 1)
    frac = (positions - left)[:, None, :]
    return x.gather(2, left[:, None, :].expand(-1, c, -1)) * (1. - frac) + x.gather(2, right[:, None, :].expand(-1, c, -1)) * frac


def perturb(x):
    b, c, n = x.shape
    u = torch.linspace(0, 1, n)[None, :]
    stretch = torch.empty(b, 1).uniform_(.84, 1.18)
    shift = torch.empty(b, 1).uniform_(-.085, .085)
    curve = torch.empty(b, 1).uniform_(-.085, .085)
    pos = (.30 + (u - .30) * stretch + shift + curve * torch.sin(math.pi * u)) * (n - 1)
    x = warp(x, pos)
    # Small stochastic response changes and short time masks regularize the patches.
    x = x * torch.empty(b, c, 1).uniform_(.85, 1.15) + .12 * torch.randn(b, c, 1)
    x = F.dropout1d(x, .07, training=True)
    center = torch.randint(n, (b, 1))
    width = torch.randint(0, 4, (b, 1))
    mask = (torch.arange(n)[None, :] - center).abs() > width
    apply = torch.rand(b, 1) < .25
    return x * ((~apply) | mask)[:, None, :]


def train(x, y, people, fold, snapshot, threads=1, seed_offset=0, max_epochs=EPOCHS):
    torch.set_num_threads(threads)
    seed = SEED + fold + seed_offset
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype='int64')
    people = np.asarray(people)
    if set(y) != set(range(8)):
        raise ValueError('Each training split must contain all eight target labels.')
    x = torch.from_numpy(np.ascontiguousarray(x, dtype='f4'))
    model = PatchEncoder(x.shape[1])
    model.center.copy_(x.mean((0, 2), keepdim=True))
    model.scale.copy_(x.std((0, 2), keepdim=True).clamp_min(.12))
    x = model.normalize(x)
    labels = torch.from_numpy(y)
    # Smoothing the parameters across updates stabilizes long runs on small groups.
    avg = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00105, weight_decay=.035)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.00008)
    people_counts = {s: (people == s).sum() for s in np.unique(people)}
    weight = np.array([people_counts[s] ** -.50 for s in people])
    weight /= weight.sum()
    pools = {(int(lab), s): np.flatnonzero((y == lab) & (people != s)) for lab, s in sorted(set(zip(y, people)))}
    for epoch in range(1, max_epochs + 1):
        ids = rng.choice(len(y), len(y), replace=True, p=weight)
        other = ids.copy()
        for (lab, s), pool in pools.items():
            where = np.flatnonzero((y[ids] == lab) & (people[ids] == s) & (rng.random(len(ids)) < .48))
            if len(where):
                other[where] = rng.choice(pool, len(where))
        model.train()
        for start in range(0, len(ids), 64):
            sl = slice(start, start + 64)
            anchor = ids[sl]
            sample = x[anchor]
            mixing = torch.rand(len(anchor), 1, 1) * .37
            sample = perturb((1. - mixing) * sample + mixing * x[other[sl]])
            target = labels[anchor]
            logits, group, word = model(sample)
            is_word = target < 4
            loss = F.cross_entropy(logits, target, label_smoothing=.065)
            loss += .22 * F.cross_entropy(group, (~is_word).long(), label_smoothing=.065)
            if bool(is_word.any()):
                loss += .36 * F.cross_entropy(word[is_word], target[is_word], label_smoothing=.065)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            optimizer.step()
            with torch.no_grad():
                retention = .93 if epoch <= 4 else .971
                torch._foreach_lerp_(list(avg.parameters()), list(model.parameters()), 1. - retention)
        lr.step()
        if epoch in SNAPSHOTS:
            snapshot(epoch, avg.eval())


@torch.inference_mode()
def predict(model, x):
    model.eval()
    probs = []
    for batch in torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32).split(80):
        raw, _, word = model(model.normalize(batch))
        p = raw.softmax(1)
        # The word-specific loss supplies conditional probabilities among valid words.
        p[:, :4] = .55 * p[:, :4] + .45 * p[:, :4].sum(1, keepdim=True) * word.softmax(1)
        probs.append(p.numpy())
    return np.concatenate(probs)


def load(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if tuple(state['labels']) != LABELS:
        raise ValueError('Unrecognized model labels.')
    model = PatchEncoder()
    model.load_state_dict(state['model'])
    return model.eval()
