"""Offline false-activation measurement on whole, labeled continuous negative takes."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby
import json

import numpy as np
from scipy.io import wavfile

from .live import Gate
from .probe import demodulate
from .segment import read_cues


NEGATIVES = ("REST", "CHEWING", "TALKING")
EDGE_S = 0.35
FILTER_PAD_S = 0.15
BATCH = 24


def _float_channel(samples):
    """Normalize only the selected slice from the memory-mapped session WAV."""
    if samples.ndim == 2:
        samples = samples[:, 0]
    if samples.dtype == np.uint8:
        return (samples.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(samples.dtype, np.signedinteger):
        return samples.astype(np.float32) / -float(np.iinfo(samples.dtype).min)
    if np.issubdtype(samples.dtype, np.floating):
        return samples.astype(np.float32, copy=False)
    raise ValueError(f"Unsupported session WAV sample type {samples.dtype}")


def _new_counts():
    return dict(takes=0, windows=0, events=0, observed_seconds=0.0,
                effective_seconds=0.0, events_per_minute=None)


def replay_negatives(bundle, clips, hop_s=.1):
    """Replay complete accepted negative takes referenced by the supplied manifest clips.

    A take contributes exposure only from its first complete window to its last
    scored window. Gate debounce and cooldown run on that timeline, resetting at
    each take. Events are always false by construction. No live actions are sent.
    """
    cfg, settings = bundle.cfg, bundle.gate
    rate = cfg.features.baseband_rate
    window_s = float(getattr(bundle, "window_s", cfg.data.window_s))
    if not np.isfinite(hop_s) or hop_s <= 0 or not np.isfinite(window_s) or window_s <= 0:
        raise ValueError("Window duration and hop must be finite and positive")
    window = round(window_s * rate)
    hop = round(hop_s * rate)
    if min(hop, window) < 1:
        raise ValueError("Window and hop must span at least one baseband sample")

    sessions = defaultdict(set)
    for clip in clips:
        if clip.probe == "on" and clip.label in NEGATIVES and clip.take:
            key = (clip.participant, clip.session, clip.path.parent.parent)
            sessions[key].add((clip.take, clip.label, str(clip.trial)))

    by_class = {name: _new_counts() for name in NEGATIVES}
    overall = _new_counts()
    events, skips = [], []
    for (participant, session, directory), requested in sorted(sessions.items()):
        metadata = json.loads((directory / "session.json").read_text())
        # Both shipped collectors use PCM16. mmap also supports their float32
        # counterpart and avoids decoding/preprocessing the full session.
        sr, recording = wavfile.read(directory / "session.wav", mmap=True)
        if int(metadata["sample_rate"]) != sr:
            raise ValueError(f"Session sample rate does not match WAV in {directory}")
        pre = round(float(metadata.get("clip_pre_s", cfg.data.clip_pre_s)) * sr)
        post = round(float(metadata.get("clip_post_s", cfg.data.clip_post_s)) * sr)
        trim = round(EDGE_S * sr)
        pad = round(FILTER_PAD_S * sr)
        groups = groupby(read_cues(directory), key=lambda r: (r.get("take", ""), r["label"],
                         r.get("status", "ok"), r.get("probe", "on"), r.get("beep", "1")))
        for (take, label, status, probe, beep), cues in groups:
            if label not in NEGATIVES or status != "ok" or probe != "on" or beep != "0":
                continue
            rows = list(cues)
            keys = {(take, label, str(row["trial"])) for row in rows}
            if not keys.intersection(requested):
                continue
            take_id = dict(participant=participant, session=session, take=take, label=label)
            if not keys <= requested or len(keys) != len(rows):
                skips.append({**take_id, "reason": "incomplete or duplicate selected trials"})
                continue
            go = np.array([round(float(row["go_sample"])) for row in rows], dtype=np.int64)
            # Continuous cues are internal markers: the first is pre seconds
            # after the start buzzer; adjacent markers are one clip length apart.
            if np.any(np.abs(np.diff(go) - (pre + post)) > 2):
                skips.append({**take_id, "reason": "non-contiguous cue times"})
                continue
            start, end = int(go[0]) - pre + trim, int(go[-1]) + post - trim
            if start - pad < 0 or end + pad > len(recording):
                skips.append({**take_id, "reason": "take outside recorded audio"})
                continue
            duration = (end - start) / sr
            last = int(np.floor((end - start) * rate / sr)) - window
            if last < hop:
                skips.append({**take_id, "reason": "insufficient post-warmup exposure"})
                continue
            starts = np.arange(0, last + 1, hop, dtype=np.int64)
            gate = Gate(bundle.n_commands, settings.threshold, settings.min_consecutive,
                        settings.cooldown_s)
            n_events = 0
            for offset in range(0, len(starts), BATCH):
                items = starts[offset:offset + BATCH]
                # Span only these overlapping windows plus enough context on both
                # sides for the zero-phase baseband FIR. The margin is shorter
                # than the discarded buzzer regions.
                first = int(items[0])
                left = start + round(first * sr / rate) - pad
                right = start + round((int(items[-1]) + window) * sr / rate) + pad
                samples = _float_channel(recording[left:right])
                bb = demodulate(samples, sr, cfg.probe, cfg.features)
                pad_bb = round(pad * rate / sr)
                windows = np.stack([bb[:, int(i) - first + pad_bb:int(i) - first + pad_bb + window]
                                    for i in items])
                if windows.shape[-1] != window:
                    raise ValueError("Demodulated replay window is too short")
                probs = np.asarray(bundle.predict_windows(windows))
                if probs.shape != (len(items), len(bundle.classes)) or not np.isfinite(probs).all():
                    raise ValueError("Invalid probabilities from replay predictor")
                for i, p in zip(items, probs):
                    now = (int(i) + window) / rate
                    fired = gate.update(p, now)
                    if fired is not None:
                        n_events += 1
                        events.append({**take_id, "session_seconds": start / sr + now,
                                       "command": bundle.classes[fired], "confidence": float(p[fired])})
            exposure = (len(starts) - 1) * hop / rate
            for counts in (by_class[label], overall):
                counts["takes"] += 1
                counts["windows"] += len(starts)
                counts["events"] += n_events
                counts["observed_seconds"] += duration
                counts["effective_seconds"] += exposure
    for counts in [overall, *by_class.values()]:
        if counts["effective_seconds"] > 0:
            counts["events_per_minute"] = 60 * counts["events"] / counts["effective_seconds"]
    return dict(overall=overall, by_class=by_class, events=events, skipped=skips,
                hop_seconds=hop / rate, window_seconds=window / rate, edge_trim_seconds=EDGE_S,
                gate=dict(threshold=float(settings.threshold), min_consecutive=int(settings.min_consecutive),
                          cooldown_seconds=float(settings.cooldown_s)),
                denominator="Per take, observed seconds exclude 0.35 s at each scheduled buzzer. "
                "Effective seconds span the first complete window end through the last scored window end. "
                "Cooldown and debounce count toward monitored time. Rates use effective seconds.")
