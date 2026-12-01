"""
Audio input sources for the voice pipeline.

Provides two implementations that emit a uniform stream of PCM S16LE,
16 kHz mono, ~20 ms byte chunks suitable for Voxtral realtime:

- MicSource      : rep microphone via `sounddevice.InputStream`
- LoopbackSource : customer side via WASAPI loopback using `soundcard`
                   (captures what the default output device is playing,
                    which on Windows == what the softphone is outputting
                    to the rep's speakers/headphones).

Both sources expose the same async iterator contract so the rest of
the pipeline does not care where audio came from:

    async with source.start():
        async for chunk_bytes in source.stream(stop_event):
            ...

An STT backend seam (`SttBackend`) is included so we can swap Mistral
Voxtral for WhisperLiveKit later without touching the rest of the
pipeline. We keep the default backend implementation in voice_rag_agent
for now (it needs the live Mistral client) and just expose the
abstract interface here for forward compatibility.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

import numpy as np

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "int16"
BLOCK_MS = 20
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_MS / 1000)  # 320 samples per chunk


class AudioSource(ABC):
    """Abstract audio source yielding PCM S16LE 16kHz mono byte chunks."""

    name: str = "source"

    @abstractmethod
    async def __aenter__(self) -> "AudioSource":  # start underlying hardware
        ...

    @abstractmethod
    async def __aexit__(self, exc_type, exc, tb) -> None:  # clean up
        ...

    @abstractmethod
    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[bytes]:
        """Yield ~20 ms PCM S16LE mono chunks until stop_event is set."""
        ...


# ============================================================
# Mic source (sounddevice InputStream)
# ============================================================

class MicSource(AudioSource):
    """Rep microphone. Wraps a blocking sounddevice.InputStream with an asyncio.Queue."""

    name = "rep"

    def __init__(self, device: Optional[int | str] = None, queue_maxsize: int = 600):
        self.device = device
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_maxsize)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stream = None  # sounddevice.InputStream

    async def __aenter__(self) -> "MicSource":
        import sounddevice as sd
        self._loop = asyncio.get_running_loop()

        def _callback(indata, frames, time_info, status):
            if status:
                # Print but do not raise; sounddevice will surface XRUNs here.
                print(f"[mic:{self.device or 'default'}] {status}")
            data = indata.copy().tobytes()
            loop = self._loop
            if loop is None:
                return
            loop.call_soon_threadsafe(self._push, data)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCK_SIZE,
            device=self.device,
            callback=_callback,
        )
        self._stream.start()
        return self

    def _push(self, chunk: bytes) -> None:
        try:
            self._queue.put_nowait(chunk)
        except asyncio.QueueFull:
            # Drop oldest to keep latency bounded.
            try:
                _ = self._queue.get_nowait()
                self._queue.put_nowait(chunk)
            except Exception:
                pass

    async def __aexit__(self, exc_type, exc, tb) -> None:
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception as err:
            print(f"[mic:{self.device or 'default'}] cleanup error: {err}")
        finally:
            self._stream = None

    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[bytes]:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(self._queue.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            if chunk is None:
                return
            yield chunk


# ============================================================
# Loopback source (WASAPI loopback via soundcard)
# ============================================================

class LoopbackSource(AudioSource):
    """
    Captures what the default speakers are playing (WASAPI loopback).
    On Windows this captures the softphone's remote party audio
    (Zoom/Teams/RingCentral/etc.) with no driver installation.

    Uses the `soundcard` library which exposes WASAPI loopback as a
    "microphone" view of the speaker device. Runs the blocking recorder
    in a thread and converts to 16 kHz mono S16LE using numpy.
    """

    name = "customer"

    def __init__(self, queue_maxsize: int = 600):
        self._queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_maxsize)
        self._task: Optional[asyncio.Task] = None
        self._stop_flag: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    async def __aenter__(self) -> "LoopbackSource":
        # Import lazily so non-Windows or missing-soundcard environments
        # don't fail at module import time.
        import soundcard  # noqa: F401
        self._loop = asyncio.get_running_loop()
        self._stop_flag = asyncio.Event()
        self._task = asyncio.create_task(self._recorder_task())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._stop_flag is not None:
            self._stop_flag.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except Exception as err:
                print(f"[loopback] cleanup error: {err}")
        self._task = None

    async def _recorder_task(self) -> None:
        """Run the blocking soundcard recorder loop in a thread."""
        assert self._stop_flag is not None
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._record_loop_blocking)

    def _record_loop_blocking(self) -> None:
        """
        Blocking worker: open the default speaker as a loopback microphone
        and continuously push 20 ms mono 16 kHz S16LE chunks.
        """
        import soundcard as sc

        try:
            speaker = sc.default_speaker()
            # soundcard exposes loopback by treating the speaker id as a mic.
            mic = sc.get_microphone(id=str(speaker.id), include_loopback=True)
        except Exception as err:
            print(f"[loopback] failed to open default speaker loopback: {err}")
            return

        try:
            # Many devices only support 44.1/48 kHz natively. Use 48 kHz then downsample.
            native_sr = 48000
            # Request ~20 ms native block size so we stay low latency.
            native_blocksize = int(native_sr * BLOCK_MS / 1000)  # 960 frames

            with mic.recorder(samplerate=native_sr, channels=2, blocksize=native_blocksize) as rec:
                while self._stop_flag is None or not self._stop_flag.is_set():
                    frames = rec.record(numframes=native_blocksize)
                    chunk_bytes = _to_pcm16_16k_mono(frames, native_sr)
                    if not chunk_bytes:
                        continue
                    self._enqueue_from_thread(chunk_bytes)
        except Exception as err:
            print(f"[loopback] recorder error: {err}")

    def _enqueue_from_thread(self, chunk_bytes: bytes) -> None:
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(self._push_main, chunk_bytes)

    def _push_main(self, chunk_bytes: bytes) -> None:
        try:
            self._queue.put_nowait(chunk_bytes)
        except asyncio.QueueFull:
            try:
                _ = self._queue.get_nowait()
                self._queue.put_nowait(chunk_bytes)
            except Exception:
                pass

    async def stream(self, stop_event: asyncio.Event) -> AsyncIterator[bytes]:
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(self._queue.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            if chunk is None:
                return
            yield chunk


# ============================================================
# Audio conversion helpers
# ============================================================

def _to_pcm16_16k_mono(frames: "np.ndarray", native_sr: int) -> bytes:
    """Convert float32 stereo (or mono) frames at native_sr to PCM16 16 kHz mono bytes."""
    if frames.size == 0:
        return b""

    # soundcard returns float32 in [-1, 1]. Make sure the array is 2-D (N, C).
    if frames.ndim == 1:
        mono = frames
    else:
        # Average channels to mono.
        mono = frames.mean(axis=1)

    # Downsample to 16 kHz using linear interpolation (no SciPy dep).
    if native_sr != SAMPLE_RATE:
        ratio = SAMPLE_RATE / native_sr
        target_len = int(round(mono.shape[0] * ratio))
        if target_len <= 0:
            return b""
        x_old = np.linspace(0.0, 1.0, num=mono.shape[0], endpoint=False, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float32)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)

    # Clip then convert to int16.
    mono = np.clip(mono, -1.0, 1.0)
    pcm16 = (mono * 32767.0).astype(np.int16)
    return pcm16.tobytes()


# ============================================================
# STT backend seam (for future WhisperLiveKit swap)
# ============================================================

class SttBackend(ABC):
    """
    Abstract STT backend. Emits finalized utterance strings from an
    incoming byte stream. This is the seam that lets us swap
    Mistral Voxtral for WhisperLiveKit (Sortformer/Diart) later.
    """

    @abstractmethod
    async def transcribe(
        self,
        audio_chunks: AsyncIterator[bytes],
        stop_event: asyncio.Event,
    ) -> AsyncIterator[dict]:
        """
        Yield dicts of {"speaker": str, "text": str, "ts": float, "is_final": bool}.
        Partials MAY be emitted with is_final=False.
        """
        ...


@asynccontextmanager
async def opened(source: AudioSource):
    """Small convenience wrapper so callers can `async with opened(src) as s`."""
    async with source as s:
        yield s
