"""Bounded-memory prediction windows from a long recording."""

from math import gcd

import numpy as np

from .probe import demodulate


def clip_windows(audio, sr, cfg):
    """Build the same shifted windows as clip evaluation, also for near-length WAVs."""
    rate = cfg.features.baseband_rate
    width = round(cfg.data.window_s * rate)
    bb = demodulate(audio, sr, cfg.probe, cfg.features)
    if bb.shape[1] < width:
        bb = np.pad(bb, ((0, 0), (0, width - bb.shape[1])), mode="edge")
    starts = [int((cfg.data.eval_offset_s + shift) * rate) for shift in cfg.train.tta_shifts_s]
    starts = np.clip(starts, 0, bb.shape[1] - width)
    return np.stack([bb[:, s:s + width] for s in starts])


def window_batches(read_frames, sr, frame_count, cfg, hop_s, *, batch_size=24):
    """Yield (window-end seconds, complex [batch, tones, samples]) in time order.

    Each block includes context for the zero-phase FIR. Aligning the beginning
    to both sample grids and restoring the global oscillator phase makes adjacent
    blocks agree with demodulating the entire recording, including at 44.1 kHz.
    """
    rate = cfg.features.baseband_rate
    width = round(cfg.data.window_s * rate)
    margin = round(cfg.data.edge_margin_s * rate)
    hop = round(hop_s * rate)
    if min(hop, width, batch_size) < 1 or margin < 0:
        raise ValueError("Window, hop and batch size must be positive and margin nonnegative")
    total = frame_count * rate // sr
    ends_at = total - width - margin
    starts = range(margin, ends_at + 1, hop)
    # Composite support of the 255-tap forward-backward filter at 2 kHz
    # is 127 ms to either side, plus a short resampling filter.
    pad = round(.20 * rate)
    grid = rate // gcd(rate, sr)
    tones = np.asarray(cfg.probe.tones_hz)
    for offset in range(0, len(starts), batch_size):
        batch = starts[offset:offset + batch_size]
        left = max(0, batch[0] - pad) // grid * grid
        raw_start = left * sr // rate
        right = batch[-1] + width + pad
        raw_stop = min(frame_count, (right * sr + rate - 1) // rate)
        audio = read_frames(raw_start, raw_stop)
        bb = demodulate(audio, sr, cfg.probe, cfg.features)
        phase = np.exp(-2j * np.pi * np.remainder(tones * raw_start, sr) / sr)
        bb *= phase[:, None]
        windows = np.stack([bb[:, s - left:s - left + width] for s in batch])
        yield (np.asarray(batch) + width) / rate, windows
