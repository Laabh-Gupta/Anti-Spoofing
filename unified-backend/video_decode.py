"""Bounded video decoder. Read one in-memory container and write a private pipe."""
import io
import json
import math
import sys
import wave
from zipfile import ZipFile

if sys.platform.startswith("linux"):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (22, 23))

import av

MAX_SECONDS = 60
MAX_FRAMES = MAX_SECONDS * 60 + 1
SAMPLES = 5
RATE = 16000
VIDEO_CODECS = {"h264", "hevc", "vp8", "vp9", "av1", "mpeg4"}
AUDIO_CODECS = {"aac", "mp3", "mp3float", "vorbis", "opus", "pcm_s16le", "pcm_s24le"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dimensions(w, h):
    require(min(w, h) >= 32 and max(w, h) <= 1920 and w*h <= 1920*1080
            and max(w, h) <= 12*min(w, h), "Use video up to 1080p, at least 32 px per side.")


def open_clip(data):
    if data[4:8] == b"ftyp":
        fmt = "mov"
    elif data.startswith(b"\x1aE\xdf\xa3"):
        fmt = "matroska"
    else:
        raise ValueError("Choose an MP4, MOV or WebM video.")
    # No file or network protocols, playlists or external media references.
    options = {"protocol_whitelist": "none", "max_streams": "8"}
    if fmt == "mov":
        options.update(enable_drefs="0", use_absolute_path="0")
    return av.open(io.BytesIO(data), format=fmt, mode="r", container_options=options)


def sample_times(data):
    # Packet timestamps also work for WebM files without a duration in their header.
    with open_clip(data) as container:
        videos = container.streams.video
        require(len(videos) == 1, "Use a file with one video track.")
        stream = videos[0]
        dimensions(stream.codec_context.width, stream.codec_context.height)
        require(stream.codec_context.name in VIDEO_CODECS, "Try an H.264 MP4 or VP9 WebM.")
        times = []
        for packet in container.demux(stream):
            if packet.pts is not None:
                times.append(float(packet.pts * packet.time_base))
            require(len(times) <= MAX_FRAMES, "Use up to 60 seconds at 60 fps.")
        require(len(times) >= 2, "Use a video with at least two frames.")
        times.sort()
        span = times[-1] - times[0]
        duration = span + span / (len(times) - 1)
        require(math.isfinite(duration) and 0 < duration <= MAX_SECONDS + .05,
                "Use a video up to 60 seconds.")
        targets = [times[0] + span * (i + .5) / SAMPLES for i in range(SAMPLES)]
        return times[0], duration, targets


def decode(data):
    start, duration, targets = sample_times(data)
    frames, pcm = [], bytearray()
    with open_clip(data) as container:
        video = container.streams.video[0]
        video.codec_context.thread_count = 2
        video.codec_context.options = {"max_pixels": str(1920 * 1088)}
        streams = [video]
        reason = "No audio track."
        if container.streams.audio:
            audio = container.streams.audio[0]
            reason = "Unsupported audio track. Try AAC or Opus."
            if (audio.codec_context.name in AUDIO_CODECS and 0 < audio.codec_context.channels <= 8
                    and 8000 <= audio.codec_context.rate <= 96000):
                streams.append(audio)
                reason = None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)

        def append_audio(frame):
            for chunk in resampler.resample(frame):
                pcm.extend(bytes(chunk.planes[0])[:chunk.samples * 2])
                require(len(pcm) <= (MAX_SECONDS + 1) * RATE * 2, "Use audio up to 60 seconds.")

        count = 0
        for packet in container.demux(*streams):
            if packet.stream.type == "audio":
                if reason is None:
                    try:
                        for sample in packet.decode():
                            append_audio(sample)
                    except av.FFmpegError:
                        reason = "Could not decode this audio track."
                continue
            for frame in packet.decode():
                count += 1
                require(count <= MAX_FRAMES, "Use up to 60 seconds at 60 fps.")
                dimensions(frame.width, frame.height)
                if frame.pts is None or not targets or frame.time < targets[0]:
                    continue
                while targets and frame.time >= targets[0]:
                    targets.pop(0)
                # Lossless handoff preserves the decoded pixels used by Smaug.
                png = io.BytesIO()
                frame.to_image().save(png, "PNG", compress_level=1)
                frames.append((round(frame.time - start, 3), png.getvalue()))
        if reason is None:
            append_audio(None)
            if len(pcm) < RATE * 2:
                reason = "Less than one second of audio."
        require(len(frames) >= 2, "Could not sample enough distinct frames from this clip.")
    result = io.BytesIO()
    with ZipFile(result, "w") as output:
        output.writestr("info.json", json.dumps({
            "times": [t for t, _ in frames], "seconds": round(duration, 2), "audio_reason": reason,
        }))
        for i, (_, pixels) in enumerate(frames):
            output.writestr(f"{i}.png", pixels)
        if reason is None:
            sound = io.BytesIO()
            with wave.open(sound, "wb") as track:
                track.setparams((1, 2, RATE, 0, "NONE", "NONE"))
                track.writeframes(pcm)
            output.writestr("track.wav", sound.getvalue())
    sys.stdout.buffer.write(result.getbuffer())


if __name__ == "__main__":
    try:
        decode(sys.stdin.buffer.read(12 * 1024 * 1024 + 1))
    except Exception as exc:
        # Only forward validation messages we control, never decoder logs or filenames.
        if type(exc) is ValueError and str(exc).startswith(("Use ", "Try ", "Choose ", "Could not sample")):
            print("TRACE:" + str(exc), file=sys.stderr)
        sys.exit(1)
