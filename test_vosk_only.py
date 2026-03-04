import os
import sys

# Check if vosk is installed
try:
    from vosk import Model, KaldiRecognizer
    import wave
    import json
except ImportError:
    print("ERROR: vosk kutubxonasi o'rnatilmagan!")
    print("O'rnatish: pip3 install vosk")
    sys.exit(1)

DATASET_PATH = "data-set-uzbek-voices"
MODEL_PATH = "vosk-model-small-en-us-0.15"

def test_audio(audio_file):
    model = Model(MODEL_PATH)
    wf = wave.open(audio_file, "rb")
    rec = KaldiRecognizer(model, wf.getframerate())
    
    text = ""
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            text += json.loads(rec.Result()).get("text", "")
    text += json.loads(rec.FinalResult()).get("text", "")
    return text

# Get 3 audio files
files = [f for f in os.listdir(DATASET_PATH) if f.endswith('.mp3')][:3]

print("Testing Vosk on Uzbek audio...\n")
for f in files:
    path = os.path.join(DATASET_PATH, f)
    print(f"File: {f}")
    result = test_audio(path)
    print(f"Result: {result}\n")
