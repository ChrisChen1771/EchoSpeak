"""Small temporal CNN for EchoSpeak 3 s, eight-tone, 500 Hz complex baseband clips.

The model consumes only baseband audio. Fit and prediction do not consume cue,
participant or device metadata. The GO cue is expected 0.75 s into each clip.
"""

import numpy as np
import torch
from scipy import ndimage, signal
from torch import nn
from torch.nn import functional as F

CLASSES = ("BACK", "MENU", "BANANA", "GO", "OKAY", "STOP", "NEXT", "APPLE",
           "REST", "CHEWING", "YAWNING", "TALKING")
BASEBAND_RATE = 500
BANDS = ((1.2, 4.5), (4.5, 10.0), (10.0, 18.0), (18.0, 36.0))
CROP = slice(94, 286, 4)  # 0.19 to 2.11 s after GO, steps of 40 ms


def features(bb, directional=False):
    """Log amplitude, path displacement and motion spectra pooled over tones."""
    bb = np.asarray(bb)
    if bb.ndim != 3 or bb.shape[1:] != (8, 1500) or not np.iscomplexobj(bb):
        raise ValueError("Expected [N, 8, 1500] complex baseband at 500 Hz")
    batches = []
    # Work in bounded batches, avoiding a second full complex ensemble in RAM.
    for start in range(0, len(bb), 64):
        h = signal.resample_poly(bb[start:start + 64], 1, 5, axis=-1)
        median_carrier = np.median(np.abs(h[..., 10:290]), axis=-1, keepdims=True)
        tone_floor = np.maximum(1e-7, .03 * np.median(median_carrier, axis=1, keepdims=True))
        h /= np.maximum(median_carrier, tone_floor)
        traces = []

        def add(power):
            env = np.sqrt(np.maximum(1e-12, ndimage.uniform_filter1d(power, size=9, axis=-1)))
            # Median and second-highest tone accommodate cancellation at individual tones.
            sorted_env = np.sort(env, axis=1)
            mid = np.log(sorted_env[:, 3:5].mean(axis=1) + 2e-5)
            strong = np.log(sorted_env[:, -2] + 2e-5)
            for amp in (mid, strong):
                baseline = np.median(amp[:, 12:56], axis=-1, keepdims=True)
                traces.extend((amp[:, CROP], np.clip(amp[:, CROP] - baseline, -5, 5)))

        slow = signal.sosfiltfilt(signal.butter(3, 16, fs=100, output="sos"), h, axis=-1)
        # Distances in the complex plane are invariant to fixed per-tone phase.
        reference = slow[..., 12:56].mean(axis=-1, keepdims=True)
        add(np.abs(slow - reference)**2)
        for step in (2, 8, 20):
            delta = np.empty_like(slow)
            delta[..., :step] = 0
            delta[..., step:] = slow[..., step:] - slow[..., :-step]
            add(np.abs(delta)**2)
        for lo, hi in BANDS:
            filt = signal.butter(2, [lo, hi], btype="bandpass", fs=100, output="sos")
            motion = signal.sosfiltfilt(filt, h, axis=-1)
            add(np.abs(motion)**2)
        if directional:
            # Complex velocity can turn back along its recent path or curve in
            # either direction. These dot/cross products survive fixed carrier phase.
            for lag in (4, 9, 16):
                velocity = np.zeros_like(slow)
                velocity[..., lag:] = slow[..., lag:] - slow[..., :-lag]
                prior = np.roll(velocity, lag, axis=-1)
                products = np.conj(prior) * velocity
                strength = np.abs(prior) * np.abs(velocity)
                numerator = (ndimage.uniform_filter1d(products.real, size=7, axis=-1)
                             + 1j*ndimage.uniform_filter1d(products.imag, size=7, axis=-1))
                denominator = ndimage.uniform_filter1d(strength, size=7, axis=-1)
                angle = numerator / np.maximum(denominator, 2e-9)
                for value in (angle.real, angle.imag, np.abs(angle.imag)):
                    traces.append(np.median(value, axis=1)[:, CROP])
            # Signed Doppler imbalance measures towards/away motion. Avoid static
            # leakage by centering every tapered local Fourier window.
            centers = np.arange(94, 286, 4)
            frames = np.lib.stride_tricks.sliding_window_view(h, 32, axis=-1)[:, :, centers-16, :]
            centered = (frames - frames.mean(axis=-1, keepdims=True)) * np.hanning(32)
            spectrum = np.abs(np.fft.fft(centered, axis=-1))**2
            for bins in ((1, 2), (3, 4), (5, 6), (7, 8, 9), (10, 11)):
                pos = spectrum[..., list(bins)].sum(axis=-1)
                neg = spectrum[..., [-b for b in bins]].sum(axis=-1)
                asymmetry = (pos - neg)/(pos + neg + 1e-9)
                traces.extend((np.median(asymmetry, axis=1), np.median(np.abs(asymmetry), axis=1)))
        batches.append(np.stack(traces, axis=1).astype(np.float32))
    if not batches:
        return np.empty((0, 51 if directional else 32, 48), dtype=np.float32)
    return np.concatenate(batches)


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(width), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1, bias=False), nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class TemporalCNN(nn.Module):
    def __init__(self, width=32, inputs=32):
        super().__init__()
        self.width, self.inputs = width, inputs
        self.register_buffer("center", torch.zeros(1, inputs, 1))
        self.register_buffer("scale", torch.ones(1, inputs, 1))
        self.encoder = nn.Sequential(
            nn.Conv1d(inputs, width, 5, padding=2, bias=False), nn.BatchNorm1d(width),
            nn.GELU(), ResidualBlock(width, 1), nn.AvgPool1d(2),
            ResidualBlock(width, 2), nn.AvgPool1d(2), ResidualBlock(width, 1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(.25), nn.Linear(4*width, 64), nn.LayerNorm(64),
            nn.GELU(), nn.Dropout(.3), nn.Linear(64, len(CLASSES)),
        )

    def forward(self, x):
        x = ((x - self.center)/self.scale).clamp(-6, 6)
        if self.training:
            # Interpolate in time to vary response delay and speaking speed.
            b, _, n = x.shape
            scale = torch.empty(b, 1).uniform_(.89, 1.12)
            shift = torch.empty(b, 1).uniform_(-.08, .08)
            grid = (torch.linspace(-1, 1, n)[None] * scale + shift).clamp(-1, 1)
            grid = torch.stack((grid, torch.zeros_like(grid)), dim=-1)[:, None]
            x = F.grid_sample(x.unsqueeze(2), grid, align_corners=True).squeeze(2)
            x = x + .10*torch.randn(b, 1, 1) + .10*torch.randn(b, x.size(1), 1)
            x = F.dropout1d(x, .08, training=True)
        z = self.encoder(x)
        pooled = torch.cat((F.adaptive_avg_pool1d(z, 3), z.amax(dim=-1, keepdim=True)), dim=-1)
        return self.classifier(pooled)


def fit_features(x, y, seed=7, *, epochs=24, width=32):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    x = torch.from_numpy(np.asarray(x, dtype=np.float32))
    y = torch.from_numpy(np.asarray(y, dtype=np.int64))
    if len(x) != len(y) or not len(x):
        raise ValueError("Expected equal nonempty feature/label arrays")
    net = TemporalCNN(width, inputs=x.size(1))
    net.center.copy_(x.mean((0, 2), keepdim=True))
    net.scale.copy_(x.std((0, 2), keepdim=True).clamp_min(.12))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.015)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00015)
    for epoch in range(epochs):
        net.train()
        for index in torch.randperm(len(x)).split(64):
            if len(index) < 2:
                continue
            logits = net(x[index])
            loss = F.cross_entropy(logits, y[index], label_smoothing=.08)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
        scheduler.step()
    return net.eval()


@torch.inference_mode()
def predict_features(model, x):
    model.eval()
    if not len(x):
        return np.empty((0, len(CLASSES)), dtype=np.float32)
    probs = [model(batch).softmax(1).numpy()
             for batch in torch.from_numpy(np.asarray(x, dtype=np.float32)).split(128)]
    return np.concatenate(probs)
