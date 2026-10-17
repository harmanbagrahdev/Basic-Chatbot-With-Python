import datetime
import os
import queue
import re
import shutil
import subprocess as sb
import tempfile
import threading
import time
import traceback
import wave
import webbrowser
from pathlib import Path
from urllib.parse import quote

import numpy as np
import ollama
import requests
import speech_recognition as sr
from faster_whisper import WhisperModel

# ---------- Config ----------
BASE_DIR = Path(__file__).parent
VOICE_MODEL = BASE_DIR / "voices" / "en_US-joe-medium.onnx"

LLM_MODEL = "llama3.2:3b"   # if tool calls are unreliable, try "qwen2.5:3b"
LLM_THREADS = 6             # physical cores; try 12 if replies get slower
FOLLOWUP_SECONDS = 20       # stay awake this long after a reply, no wake word needed
MAX_ENERGY_THRESHOLD = 1500 # stops a noisy calibration from deafening the mic

WAKE_RE = re.compile(r"^\s*(?:hey\s+|ok\s+)?(?:friday|fry day|frida)\b[\s,.!?]*", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CLAUSE_END = re.compile(r"(?<=[,;:])\s+")
CANCEL_RE = re.compile(r"\b(cancel|never ?mind|forget it|stop)\b", re.I)

SYSTEM_PROMPT = (
    "You are Friday, Harman's personal AI assistant: calm, direct and slightly witty. "
    "Replies are spoken aloud: keep them under 25 words unless asked for detail, "
    "with no lists, markdown or emojis. Say 'Sir' only occasionally. "
    "When the user clearly asks for something you can do, do it; otherwise answer in words. "
    "You can open YouTube, the browser, the calculator and VS Code, play songs, "
    "tell the time and date, and answer questions. You cannot do calculations, "
    "search the web, read websites, or manage calendars, email or smart-home devices."
)

history = []
pending = {"action": None}  # set when Friday asked a question and waits for the answer

whisper = WhisperModel("small", device="cpu", compute_type="int8")

recognizer = sr.Recognizer()
recognizer.dynamic_energy_threshold = True
recognizer.pause_threshold = 1.5          # seconds of silence that end a phrase
recognizer.non_speaking_duration = 0.6
mic = sr.Microphone()


# ---------- Speech input ----------
def calibrate():
    with mic as source:
        print("Calibrating, stay quiet for a moment...")
        recognizer.adjust_for_ambient_noise(source, duration=1.5)
    measured = recognizer.energy_threshold
    recognizer.energy_threshold = min(measured, MAX_ENERGY_THRESHOLD)
    print(f"Energy threshold: {measured:.0f} (using {recognizer.energy_threshold:.0f})")


def listen():
    with mic as source:
        print("Listening...")
        return recognizer.listen(source, timeout=None, phrase_time_limit=10)


def transcribe(audio):
    raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    segments, _ = whisper.transcribe(
        samples,
        language="en",
        vad_filter=True,
        initial_prompt="Friday, open calculator. Friday, what time is it.",
    )
    return " ".join(seg.text for seg in segments).strip()


# ---------- Speech output (pipelined: text -> synthesize -> play) ----------
try:
    from piper import PiperVoice
    voice = PiperVoice.load(str(VOICE_MODEL))  # load once, reuse for every sentence
except Exception as e:
    print("Piper Python API unavailable, using the piper command instead:", e)
    voice = None


def play_wav(path):
    for player in (["pw-play"], ["paplay"], ["aplay", "-q"]):
        if shutil.which(player[0]):
            sb.run(player + [str(path)])
            return
    print("No audio player found (install pipewire or alsa-utils).")


def synthesize(text, path):
    """Write speech for `text` to a wav file. Returns True on success."""
    if voice is not None:
        try:
            with wave.open(str(path), "wb") as wf:
                voice.synthesize_wav(text, wf)
            return True
        except Exception as e:
            print("Piper API error, falling back to the command:", e)
    result = sb.run(
        ["piper", "--model", str(VOICE_MODEL), "--output_file", str(path)],
        input=text,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        print("PIPER ERROR:", result.stderr)
        return False
    return True


class Speaker:
    """Say sentences in order. Synthesis of the next one overlaps playback of the current one."""

    def __init__(self):
        self.text_q = queue.Queue()
        self.play_q = queue.Queue()
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def say(self, text):
        text = text.strip()
        if text:
            print(f"TTS >>> {text}")
            self.text_q.put(text)

    def wait(self):
        """Block until everything queued has been spoken (so the mic doesn't hear us)."""
        self.text_q.join()
        self.play_q.join()

    def _synth_loop(self):
        while True:
            text = self.text_q.get()
            try:
                fd, name = tempfile.mkstemp(suffix=".wav", dir=BASE_DIR)
                os.close(fd)
                path = Path(name)
                if synthesize(text, path):
                    self.play_q.put(path)
                else:
                    path.unlink(missing_ok=True)
            except Exception:
                traceback.print_exc()
            finally:
                self.text_q.task_done()

    def _play_loop(self):
        while True:
            path = self.play_q.get()
            try:
                play_wav(path)
            except Exception:
                traceback.print_exc()
            finally:
                path.unlink(missing_ok=True)
                self.play_q.task_done()


speaker = Speaker()


def speak(text):
    """Say something and wait until it has finished."""
    speaker.say(text)
    speaker.wait()


# ---------- Tools (the LLM decides which one to call) ----------
def launch(*candidates):
    """Start the first installed program from the list."""
    for name in candidates:
        if shutil.which(name):
            sb.Popen([name], stdout=sb.DEVNULL, stderr=sb.DEVNULL)
            return True
    return False


def open_app(app="", **_):
    app = app.lower()
    if app == "youtube":
        webbrowser.open("https://youtube.com")
        return "Opening YouTube."
    if app == "browser":
        webbrowser.open("https://www.google.com")
        return "Opening the browser."
    if app == "calculator":
        if launch("kcalc", "gnome-calculator", "qalculate-gtk", "galculator"):
            return "Opening the calculator."
        return "I couldn't find a calculator, Sir."
    if app in ("vscode", "vs code", "code"):
        if launch("code", "code-oss", "vscodium"):
            return "Opening VS Code."
        return "I couldn't find VS Code, Sir."
    return f"I don't know how to open {app}, Sir."


def play_song(query="", **_):
    query = query.strip().strip("\"'")
    if not query:
        pending["action"] = "play_song"  # the next thing you say is the song
        return "What should I play, Sir?"
    search_url = f"https://www.youtube.com/results?search_query={quote(query)}"
    try:
        html = requests.get(search_url, timeout=10).text
        ids = re.findall(r"watch\?v=(\S{11})", html)
    except requests.RequestException:
        ids = []
    webbrowser.open(f"https://www.youtube.com/watch?v={ids[0]}" if ids else search_url)
    return f"Playing {query}."


def get_time(**_):
    return f"It's {datetime.datetime.now().strftime('%-I:%M %p')}."


def get_date(**_):
    return f"Today is {datetime.datetime.now().strftime('%A, %B %-d')}."


TOOL_FUNCS = {
    "open_app": open_app,
    "play_song": play_song,
    "get_time": get_time,
    "get_date": get_date,
}

TOOLS = [
    {"type": "function", "function": {
        "name": "open_app",
        "description": "Open an application or website on the user's computer.",
        "parameters": {"type": "object", "properties": {
            "app": {"type": "string", "enum": ["youtube", "browser", "calculator", "vscode"]},
        }, "required": ["app"]},
    }},
    {"type": "function", "function": {
        "name": "play_song",
        "description": "Play a song or video on YouTube.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string",
                      "description": "Exactly the song name and artist the user said. "
                                     "Leave empty if the user did not name one."},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_time",
        "description": "Get the current local time.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "get_date",
        "description": "Get today's date and weekday.",
        "parameters": {"type": "object", "properties": {}},
    }},
]

# Cues decide whether tools are offered to the model at all (one fast call when
# there is no cue), and they veto tool calls nobody asked for.
TOOL_CUES = {
    "open_app": r"\b(open|launch|start|run|go to|pull up|bring up)\b",
    "play_song": r"\b(play|put on|listen to)\b",
    "get_time": r"\bwhat time\b|\btime is it\b|\b(current|tell me the|the) time\b(?!\s+complexity)",
    "get_date": r"\b(date|what day|which day|what is today|what's today)\b",
}


def tool_allowed(name, prompt):
    cue = TOOL_CUES.get(name)
    return bool(cue and re.search(cue, prompt, re.I))


def needs_tools(prompt):
    return any(tool_allowed(name, prompt) for name in TOOL_CUES)


def query_matches_speech(query, prompt):
    """True if the song name the model picked is really made of words the user said."""
    words = re.findall(r"[a-z0-9']+", query.lower())
    heard = set(re.findall(r"[a-z0-9']+", prompt.lower()))
    return bool(words) and sum(w in heard for w in words) / len(words) >= 0.6


# ---------- LLM ----------
def clean(text):
    return re.sub(r"[*_`#]", "", text or "").strip()


def llm_options(num_predict):
    return {"num_predict": num_predict, "temperature": 0.2, "num_thread": LLM_THREADS}


def chat(use_tools, stream=False):
    kwargs = dict(
        model=LLM_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history[-6:],
        keep_alive="30m",
        options=llm_options(100),
        stream=stream,
    )
    if use_tools:
        kwargs["tools"] = TOOLS
    return ollama.chat(**kwargs)


def warm_up():
    """Load the model into RAM at startup so the first answer isn't slow."""
    try:
        ollama.chat(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            keep_alive="30m",
            options=llm_options(1),
        )
    except Exception as e:
        print("LLM warm-up failed:", e)


def ready_chunks(buffer, first):
    """Split streamed text into pieces that can be spoken now; return (chunks, rest).
    Before anything has been spoken, also split at the first comma to start sooner."""
    parts = SENTENCE_END.split(buffer)
    chunks, rest = parts[:-1], parts[-1]
    if first and not chunks:
        sub = CLAUSE_END.split(rest)
        if len(sub) > 1 and len(sub[0]) >= 20:
            chunks, rest = [sub[0]], " ".join(sub[1:])
    return chunks, rest


def stream_reply(start):
    """Stream the model's answer and speak it piece by piece as soon as it is ready."""
    buffer, full, first = "", "", True
    for chunk in chat(False, stream=True):
        piece = chunk.message.content or ""
        buffer += piece
        full += piece
        chunks, buffer = ready_chunks(buffer, first)
        for text in chunks:
            text = clean(text)
            if not text:
                continue
            if first:
                print(f"First words after {time.perf_counter() - start:.2f}s")
                first = False
            speaker.say(text)
    tail = clean(buffer)
    if tail:
        if first:
            print(f"First words after {time.perf_counter() - start:.2f}s")
        speaker.say(tail)
    return clean(full)


def respond(prompt):
    """Decide what to do with the request and speak the result."""
    if pending["action"] == "play_song":  # Friday asked what to play
        pending["action"] = None
        if CANCEL_RE.search(prompt):
            speaker.say("Okay, Sir.")
            return
        if not needs_tools(prompt):  # a bare song name
            speaker.say(play_song(prompt))
            return

    history.append({"role": "user", "content": prompt})
    start = time.perf_counter()
    use_tools = needs_tools(prompt)
    print(f"(tools {'on' if use_tools else 'off'})")
    reply = ""
    try:
        if use_tools:
            msg = chat(True).message
            calls = [c for c in (msg.tool_calls or []) if tool_allowed(c.function.name, prompt)]
            if calls:
                print(f"LLM took {time.perf_counter() - start:.2f}s")
                results = []
                for call in calls:
                    name = call.function.name
                    args = dict(call.function.arguments or {})
                    if name == "play_song" and not query_matches_speech(args.get("query", ""), prompt):
                        args["query"] = ""  # model made up a song: ask the user instead
                    print(f"TOOL: {name}({args})")
                    try:
                        results.append(TOOL_FUNCS[name](**args))
                    except Exception as e:
                        print("Tool error:", e)
                        results.append("Sorry Sir, that action failed.")
                history.pop()  # keep actions out of chat memory so the model keeps using tools
                speaker.say(" ".join(results))
                return
            if msg.tool_calls:
                print("TOOL rejected, answering in words instead")
                reply = stream_reply(start)
            else:
                reply = clean(msg.content)
                speaker.say(reply)
        else:
            reply = stream_reply(start)
    except Exception as e:
        print("LLM error:", e)
        history.pop()
        speaker.say("Sorry Sir, my language model is unavailable.")
        return

    print(f"Reply finished after {time.perf_counter() - start:.2f}s")
    if reply:
        history.append({"role": "assistant", "content": reply})
    else:
        history.pop()
        speaker.say("Sorry Sir, I didn't catch that.")


def run_command(command):
    respond(command)
    speaker.wait()  # finish speaking before the mic opens again


# ---------- Main loop ----------
def main():
    speak("Initializing system")
    loader = threading.Thread(target=warm_up, daemon=True)
    loader.start()
    calibrate()
    print("Loading language model...")
    loader.join()  # don't start listening until the model is ready
    awake_until = 0.0

    while True:
        try:
            audio = listen()
            t0 = time.perf_counter()
            text = transcribe(audio)
            print(f"Whisper took {time.perf_counter() - t0:.2f}s")
            print("You said:", text)
            if not text:
                continue

            m = WAKE_RE.match(text)
            if m:
                command = text[m.end():].lower().strip(" ,.!?")
                if not command:  # only the name was said
                    speak("Yes Sir!")
                    awake_until = time.time() + FOLLOWUP_SECONDS
                    continue
            elif time.time() < awake_until:
                command = text.lower().strip(" ,.!?")
            else:
                print("(ignored, no wake word)")
                continue

            run_command(command)
            awake_until = time.time() + FOLLOWUP_SECONDS

        except sr.WaitTimeoutError:
            continue
        except KeyboardInterrupt:
            break
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()