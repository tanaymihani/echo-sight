"""Speech output (streamed sentence by sentence) and push-to-talk speech input."""

import queue
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable

from echosight.rag import as_heard

_SENTENCE = re.compile(r"(.+?[.!?])(?:\s+|$)", re.S)


_LINK = re.compile(r"\s*\(?https?://[^\s)]+\)?")


def spoken_passage(text: str) -> str:
    """A passage of the document as it should be heard: without web addresses, and each list item its own sentence."""
    lines = [re.sub(r"^[•\-]\s*", "", line.strip()) for line in re.split(r"\n|(?=• )", _LINK.sub("", text))]
    lines = [line for line in lines if line]
    return " ".join(line if line[-1] in ".!?:;," or n == len(lines) or not (nxt := lines[n])[:1].isupper() else line + "."
                    for n, line in enumerate(lines, 1))


class SentenceStream:
    """Collects streamed LLM tokens and hands complete sentences to `emit`, worded for listening (see as_heard)."""

    def __init__(self, emit: Callable[[str], None]):
        self.emit = emit
        self.buffer = ""

    def feed(self, delta: str) -> None:
        self.buffer += delta
        while True:
            match = _SENTENCE.match(self.buffer)
            # A period at the very end can still be inside "e.g." or "5.30": only a space after it ends the sentence.
            if not match or match.end() == match.end(1):
                return
            sentence, self.buffer = match.group(1), self.buffer[match.end():]
            if self.buffer.lstrip().startswith("["):
                marker_end = self.buffer.find("]")
                if marker_end < 0:
                    self.buffer = sentence + " " + self.buffer
                    return
                self.buffer = self.buffer[marker_end + 1:]
            self._emit(sentence)

    def flush(self) -> None:
        if self.buffer.strip():
            self._emit(self.buffer)
        self.buffer = ""

    def _emit(self, text: str) -> None:
        text = as_heard(text)
        if text:
            self.emit(text)


class Speaker:
    """Speaks queued text on a background thread so audio starts while the answer is still streaming."""

    def __init__(self, rate: int = 190, enabled: bool = True):
        self.rate = rate
        self.enabled = enabled
        self.queue: queue.Queue[str] = queue.Queue()
        self._say = shutil.which("say")      # macOS built-in voice
        self._process = self._engine = None
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    def say(self, text: str) -> None:
        if self.enabled and text.strip():
            self.queue.put(text)

    def wait(self) -> None:
        if self.enabled:
            self.queue.join()

    def stop(self) -> None:
        """Silence current speech and drop anything queued."""
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break
            self.queue.task_done()
        if self._process and self._process.poll() is None:
            self._process.terminate()

    def _run(self) -> None:
        warned = False
        while True:
            text = self.queue.get()
            try:
                self._speak(text)
            except Exception as error:          # no voice installed, such as Linux without eSpeak: go on in writing
                if not warned:
                    print(f"\nThis computer can't read the answers aloud ({error}). They are still printed here.", file=sys.stderr)
                warned = True
            finally:
                self.queue.task_done()

    def _speak(self, text: str) -> None:
        if self._say:       # in a session of its own, so Ctrl-C reaches the app first and stop() can drop the whole queue
            self._process = subprocess.Popen([self._say, "-r", str(self.rate), text], start_new_session=True)
            self._process.wait()
            return
        if not self._engine:
            import pyttsx3
            self._engine = pyttsx3.init()
        self._engine.setProperty("rate", self.rate)
        self._engine.say(text)
        self._engine.runAndWait()


class MicrophoneError(RuntimeError):
    """No microphone can be used."""


class Listener:
    """Push-to-talk speech recognition: press Enter to start and again to stop, then transcribe locally."""

    SAMPLE_RATE = 16_000
    # Words to expect. With them it understood 52 of 54 spoken commands instead of 40 (six synthetic voices), and OSCCR.
    HINT = "Help. Repeat that. Slower. Faster. Goodbye. Quit. A question about OSCCR, a hearing or a sanction."

    def __init__(self, model: str = "base.en"):
        from faster_whisper import WhisperModel

        from echosight.index import from_disk_first
        self.model = from_disk_first(WhisperModel, model, device="cpu", compute_type="int8")

    def listen(self) -> str:
        """What was said, or an empty text if nothing was understood (a muted microphone sounds like silence)."""
        import numpy as np
        try:
            import sounddevice as sd
        except OSError as error:                # its PortAudio library is missing
            raise MicrophoneError(str(error)) from error

        frames = []
        input("Press Enter, then speak your question. Press Enter again when you are done.")
        try:
            with sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1, dtype="float32",
                                callback=lambda data, *_: frames.append(data.copy())):
                input("Listening...")
        except sd.PortAudioError as error:
            raise MicrophoneError(str(error)) from error
        if not frames:
            return ""
        return self.transcribe(np.concatenate(frames)[:, 0])

    def transcribe(self, audio) -> str:
        """Speech to text for a 16 kHz float array or an audio file path."""
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=True, initial_prompt=self.HINT)
        return " ".join(s.text.strip() for s in segments).strip()
