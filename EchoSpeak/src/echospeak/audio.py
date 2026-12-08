"""WAV I/O and (optional) sound-card helpers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import wave

import numpy as np
from scipy.io import wavfile


def float_channel(data: np.ndarray, channel: int = 0) -> np.ndarray:
    """Convert one selected channel of PCM or floating point WAV data to float32."""
    if data.ndim == 2:
        data = data[:, min(channel, data.shape[1] - 1)]
    if data.dtype == np.uint8:
        return (data.astype(np.float32) - 128.0) / 128.0
    if np.issubdtype(data.dtype, np.signedinteger):
        return data.astype(np.float32) / -float(np.iinfo(data.dtype).min)
    return data.astype(np.float32, copy=False)


def read_wav(path: str | Path, channel: int = 0) -> tuple[np.ndarray, int]:
    """Read a WAV as float32 in [-1, 1]. Multi-channel files use ``channel``."""
    sr, data = wavfile.read(str(path))
    return float_channel(data, channel), int(sr)


@contextmanager
def open_wav_frames(path: str | Path, channel: int = 0):
    """Yield (sample rate, frame count, read(start, stop)) without loading a full WAV."""
    try:
        sr, data = wavfile.read(str(path), mmap=True)
    except ValueError as exc:
        if "mmap=True not compatible" not in str(exc):
            raise
    else:
        def read(start, stop):
            return float_channel(data[start:stop], channel)
        try:
            yield int(sr), len(data), read
        finally:
            del read, data
        return

    # SciPy cannot memory-map packed 24-bit PCM. Seek its interleaved samples
    # directly and reconstruct the same left-justified integers used by SciPy.
    with wave.open(str(path), "rb") as source:
        width = source.getsampwidth()
        channels = source.getnchannels()
        dtype = np.dtype("<i4" if width <= 4 else "<i8")
        def read(start, stop):
            source.setpos(start)
            packed = np.frombuffer(source.readframes(stop - start), dtype=np.uint8).reshape(-1, channels, width)
            full = np.zeros((len(packed), channels, dtype.itemsize), dtype=np.uint8)
            full[:, :, -width:] = packed
            return float_channel(full.view(dtype).reshape(-1, channels), channel)
        yield source.getframerate(), source.getnframes(), read


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int, pcm16: bool = False) -> None:
    """Write a WAV: float32 by default, or 16-bit PCM (half the size; enough for a 16/24-bit mic)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(audio, dtype=np.float32)
    if pcm16:
        x = np.round(np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16)
    wavfile.write(str(path), int(sample_rate), x)


def require_sounddevice():
    try:
        import sounddevice as sd  # noqa: F401
    except (ImportError, OSError) as exc:  # pragma: no cover - hardware dependent
        raise SystemExit("This command needs the 'sounddevice' package and PortAudio: "
                         "pip install -e '.[audio]'") from exc
    return sd


def list_devices() -> str:  # pragma: no cover - hardware dependent
    sd = require_sounddevice()
    return str(sd.query_devices())


def parse_device(value: str | None):
    if value is None or value == "":
        return None
    return int(value) if value.lstrip("-").isdigit() else value
