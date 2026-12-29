"""Speech output (streamed sentence by sentence) and push-to-talk speech input."""

import os
import queue
import re
import select
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable

from echosight.rag import as_heard

try:
    import termios
except ImportError:         # Windows
    termios = None

_SENTENCE = re.compile(r"(.+?[.!?])(?:\s+|$)", re.S)


def typed_early() -> str:
    """The last line that was typed before the app asked for one. An empty line does not count: an impatient Enter would cut the
    answer off. A line without its Enter stays in the terminal, so it can be finished."""
    line = ""
    while termios and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        read = os.read(sys.stdin.fileno(), 4096)
        if not read:                # Ctrl-D
            break
        line = read.decode(errors="ignore").strip() or line
    return line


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
        self.queue: queue.Queue[tuple[int, str]] = queue.Queue()      # each text with the number of stops before it
        self.stops, self._starting = 0, threading.Lock()
        self._say = shutil.which("say")      # macOS built-in voice
        self._process = self._engine = None
        if enabled:
            threading.Thread(target=self._run, daemon=True).start()

    @property
    def busy(self) -> bool:
        return self.queue.unfinished_tasks > 0

    def say(self, text: str) -> None:
        if self.enabled and text.strip():       # stop() can end the `say` program at once, but any other voice only after a sentence
            for part in [text] if self._say else re.split(r"(?<=[.!?])\s+", text):
                self.queue.put((self.stops, part))

    def wait(self) -> None:
        self.queue.join()

    def stop(self) -> None:
        """Silence current speech and drop anything queued."""
        with self._starting:                # a voice that is just being started is stopped as well
            self.stops += 1
            if self._process:
                self._process.terminate()

    def _run(self) -> None:
        warned = False
        while True:
            stops, text = self.queue.get()
            try:
                self._speak(text, stops)
            except Exception as error:          # no voice installed, such as Linux without eSpeak: go on in writing
                if not warned:
                    print(f"\nThis computer can't read the answers aloud ({error}). They are still printed here.", file=sys.stderr)
                warned = True
            finally:
                self.queue.task_done()

    def _speak(self, text: str, stops: int) -> None:
        with self._starting:
            if stops < self.stops:
                return
            if self._say:       # in a session of its own, so Ctrl-C reaches the app first and stop() can drop the whole queue
                self._process = subprocess.Popen([self._say, "-r", str(self.rate), "--", text], start_new_session=True)
        if self._process:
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


def play_tone(sd, hertz: int) -> None:
    """A short, soft sound."""
    import numpy as np
    rate = 44_100
    time = np.arange(int(0.15 * rate)) / rate
    try:
        sd.play((0.3 * np.hanning(time.size) * np.sin(2 * np.pi * hertz * time)).astype("float32"), rate, blocking=True)
    except sd.PortAudioError:       # nothing to play it on
        pass


class Listener:
    """Records a question from the microphone and turns it into text on this computer."""

    SAMPLE_RATE = 16_000
    # Words to expect. With them it understood 52 of 54 spoken commands instead of 40 (six synthetic voices), and OSCCR.
    HINT = "Help. Repeat that. Slower. Faster. Goodbye. Quit. A question about OSCCR, a hearing or a sanction."

    def __init__(self, model: str = "base.en"):
        from faster_whisper import WhisperModel

        from echosight.index import from_disk_first
        self.model = from_disk_first(WhisperModel, model, device="cpu", compute_type="int8")

    def listen(self) -> str:
        """What is said until Enter is pressed, or typed instead, or an empty text if nothing was understood (a muted microphone
        sounds like silence). A high tone says that the microphone is on, a low one that it is off again."""
        import numpy as np
        try:
            import sounddevice as sd
        except OSError as error:                # its PortAudio library is missing
            raise MicrophoneError(str(error)) from error

        frames = []
        try:
            with sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1, dtype="float32",
                                callback=lambda data, *_: frames.append(data.copy())):
                play_tone(sd, 880)
                frames.clear()              # the tone is not part of the question
                typed = typed_early() or input("Listening... Press Enter when you are done.").strip()
        except sd.PortAudioError as error:
            raise MicrophoneError(str(error)) from error
        play_tone(sd, 440)
        if typed or not frames:
            return typed
        return self.transcribe(np.concatenate(frames)[:, 0])

    def transcribe(self, audio) -> str:
        """Speech to text for a 16 kHz float array or an audio file path."""
        segments, _ = self.model.transcribe(audio, language="en", vad_filter=True, initial_prompt=self.HINT)
        return " ".join(s.text.strip() for s in segments).strip()
