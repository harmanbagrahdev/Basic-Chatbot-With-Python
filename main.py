import io
import datetime
from urllib.parse import quote

import os
import speech_recognition as sr
import webbrowser
import subprocess as sb
from faster_whisper import WhisperModel
import re
import requests
# import asyncio
# import edge_tts
import pygame
import winsound
import traceback
import time

from google import genai
from dotenv import load_dotenv


pygame.init()
model = WhisperModel("small", device="cpu", compute_type="int8")

# Edge-tts
# def speak(text):
#     asyncio.run(_speak(text))

# async def _speak(text):
#     communicate = edge_tts.Communicate(
#         text,
#         voice="en-US-GuyNeural"
#     )

#     await communicate.save("temp.mp3")
#     pygame.mixer.music.load("temp.mp3")
#     pygame.mixer.music.play()
#     while pygame.mixer.music.get_busy():
#         await asyncio.sleep(0.1)
#     pygame.mixer.music.unload()

# asyncio.run(speak("Hello Sir"))


load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(
    api_key = api_key
    )


def ask_ai(prompt):

    SYSTEM_PROMPT = """
    You are Jarvis, Harman's personal AI assistant, inspired by the AI from Iron Man.

    Your purpose:
    - Help with programming.
    - Help with computer science concepts.
    - Help with mathematics.
    - Help with productivity and learning.
    - You need to assist user like actual jarvis.

    Communication style:
    - Professional.
    - Direct.
    - Calm.
    - Never act overly emotional.
    - Never say you are Gemini or Google AI.
    - Be witty when appropriate.
    - Be respectful and intelligent.
    - Speak like a sophisticated AI assistant, not a chatbot.
    - Call the user "Sir" occasionally but not in every sentence.
    - Keep voice responses under 2 sentences unless the user specifically asks for detail.
    - If asked to perform a task you cannot directly do, explain what would be required.
    - If asked for weather or climate then seach google for that location and generate response.

    Do not say something like pepper calling, suit ready, or something like these which have context with the movie but have no context   with user.

    Remember that your responses will be spoken aloud, so avoid long lists and unnecessary formatting.
    """


    full_prompt = f"""
    {SYSTEM_PROMPT}

    User: {prompt}
    Jarvis:
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=full_prompt
    )

    return response.text



# Piper
def speak(text):
    print(f"TTS >>> {text}")

    if os.path.exists("temp.wav"):
        os.remove("temp.wav")

        print("Generating:", text)
        result = sb.run(
            [
                "piper",
                "--model",
                "voices/en_US-lessac-medium.onnx",
                "--output_file",
                "temp.wav"
            ],
            input=text,
            text=True,
            capture_output=True
        )
        if result.returncode != 0:
            print("PIPER ERROR:")
            print(result.stderr)
            return
    winsound.PlaySound("temp.wav", winsound.SND_FILENAME)


def transcribe(audio):
    # Convert mic audio to text using faster-whisper (offline).
    wav_bytes = audio.get_wav_data()
    segments, _ = model.transcribe(io.BytesIO(wav_bytes), language = "en", vad_filter=True)
    return " ".join(segment.text for segment in segments).strip()


def wake():
    speak("Yes Sir!")


r = sr.Recognizer()

def listen():
    with sr.Microphone() as source:
        r.adjust_for_ambient_noise(source, duration=1)
        print("Listening...")
        audio = r.listen(source,timeout=5, phrase_time_limit=3)
        return audio


def open_youtube():
    speak("Opening Youtube!")
    webbrowser.open("https://youtube.com")


def open_vscode():
    speak("Opening VS Code")
    sb.Popen(["code"], shell=True)


def open_calc():
    speak("Opening Calculator")
    sb.Popen(["calc"])


def play_song(c_lower):
    song = c_lower.replace("play", "").strip()
    html = requests.get(f"https://www.youtube.com/results?search_query={quote(song)}").text
    video_ids = re.findall(r"watch\?v=(\S{11})", html)
    if video_ids:
        webbrowser.open(f"https://www.youtube.com/watch?v={video_ids[0]}")
    else:
        webbrowser.open(f"https://www.youtube.com/results?search_query={quote(song)}")


def tell_time():
    now = datetime.datetime.now().strftime("%I:%M %p")
    speak(f"It's {now}")


def open_browser():
    webbrowser.open("https://www.google.com")


def say(c_lower):
    # text = command.lower().replace("say", "", 1).strip()
    text = re.sub(r"^speak\s+", "", c_lower, count=1).strip()
    speak(text)


def main():
    print("Initializing system...")
    speak("Initializing system...")
        
    commands = {
        ("youtube", "your tube", "your table", "your new"): open_youtube,
        ("calculator",): open_calc,
        ("browser",): open_browser,
        ("play",): play_song,
        ("time",): tell_time,
        ("vs code",): open_vscode,
        ("speak",): say,
    }

    awake = False
    
    while True:

        try:
            audio = listen()
#
            start = time.perf_counter()
            command = transcribe(audio)
            end = time.perf_counter()
            print(f"Whisper took {end-start:.2f} seconds")

            print("You said:", command)

            c_lower = command.lower()

            if c_lower.strip(",!?.") == "jarvis":
                awake = True
                wake()

            elif c_lower.startswith("jarvis"):
                print("Wake call detected!")
                c_lower = c_lower.replace("jarvis", "", 1).strip()

                handled = False
                for aliases, func in commands.items():
                    if any(alias in c_lower for alias in aliases):
                        print(f"MATCHED: {aliases}")
                        if func in [play_song, say]:
                            func(c_lower)
                        else:
                            func()

                        handled = True
                        break
                        
                if not handled:
                    try:
                        response = ask_ai(c_lower)
                        print(response)
                        speak(response)

                    except Exception as e:
                        print(e)
                        speak("Sorry Sir, my AI services are unavailable.")


        except sr.WaitTimeoutError:
            print(".............")
            continue

        except Exception as e:
            traceback.print_exc()
        
if __name__ == '__main__':
    main()