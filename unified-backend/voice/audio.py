"""Common decoding and windowing for training and serving."""
import io
import math
from functools import lru_cache

import soundfile as sf
import torch
import torchaudio.transforms as T

RATE = 16000
MAX_SECONDS = 180
# Limit resampling kernel size for untrusted sample rates.
SAMPLE_RATES = {8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000}


@lru_cache(maxsize=len(SAMPLE_RATES))
def resampler(rate):
    return T.Resample(rate, RATE)


def decode(source):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    with sf.SoundFile(source) as audio:
        rate = audio.samplerate
        if audio.format not in {"WAV", "WAVEX", "MP3", "FLAC"}:
            raise ValueError("Use WAV, MP3 or FLAC audio.")
        if rate not in SAMPLE_RATES or audio.channels > 2:
            raise ValueError("Use mono or stereo speech at a standard sample rate.")
        if audio.frames > MAX_SECONDS * rate:
            raise ValueError(f"Use a clip up to {MAX_SECONDS} seconds long.")
        values = audio.read(frames=MAX_SECONDS * rate, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(values).mean(dim=1)
    if not waveform.numel() or not torch.isfinite(waveform).all() or waveform.abs().max() > 10:
        raise ValueError("Invalid audio samples.")
    return waveform if rate == RATE else resampler(rate)(waveform)


def windows(waveform, seconds, repeat=False):
    """Evenly space full windows, covering both ends without a tiny padded tail."""
    size = seconds * RATE
    n = waveform.numel()
    if n < size:
        if repeat:
            return waveform.repeat(math.ceil(size / n))[:size].unsqueeze(0)
        return torch.nn.functional.pad(waveform, (0, size - n)).unsqueeze(0)
    count = math.ceil(n / size)
    starts = torch.linspace(0, n - size, count).round().long().tolist()
    return torch.stack([waveform[i:i + size] for i in starts])
