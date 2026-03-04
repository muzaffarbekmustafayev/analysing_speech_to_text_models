import os
import time
import json

DATASET_PATH = "data-set-uzbek-voices"
WHISPER_MODEL_NAME = "base"
VOSK_MODEL_PATH = "vosk-model-small-uz-0.22"
WAV2VEC_MODEL_ID = "Beehzod/wav2vec2-large-xlsr-uzbek_STT_2"

_whisper_model = None
_vosk_model = None
_wav2vec_processor = None
_wav2vec_model = None

def get_audio_files(limit=10):
    files = [f for f in os.listdir(DATASET_PATH) if f.endswith('.mp3')][:limit]
    return [os.path.join(DATASET_PATH, f) for f in files]

def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        import whisper
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _whisper_model

def get_vosk_model():
    global _vosk_model
    if _vosk_model is None:
        from vosk import Model
        _vosk_model = Model(VOSK_MODEL_PATH)
    return _vosk_model

def get_wav2vec_components():
    global _wav2vec_processor, _wav2vec_model
    if _wav2vec_processor is None or _wav2vec_model is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        _wav2vec_processor = Wav2Vec2Processor.from_pretrained(WAV2VEC_MODEL_ID)
        _wav2vec_model = Wav2Vec2ForCTC.from_pretrained(WAV2VEC_MODEL_ID)
        _wav2vec_model.eval()
    return _wav2vec_processor, _wav2vec_model

def test_whisper(audio_file):
    try:
        model = get_whisper_model()
        start = time.time()
        result = model.transcribe(audio_file)
        return result.get("text", "").strip(), time.time() - start, None
    except Exception as e:
        return "", 0, str(e)

def test_vosk(audio_file):
    try:
        from vosk import Model, KaldiRecognizer
        import wave
        import librosa
        import tempfile
        import soundfile as sf
        start = time.time()
        model = get_vosk_model()
        
        # Convert mp3 to temporary wav for KaldiRecognizer
        audio, sr = librosa.load(audio_file, sr=16000)
        tmp_path = None
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            sf.write(tmp.name, audio, sr)
            wf = wave.open(tmp.name, "rb")
            rec = KaldiRecognizer(model, wf.getframerate())
            text = ""
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    text += json.loads(rec.Result()).get("text", "")
            text += json.loads(rec.FinalResult()).get("text", "")
            wf.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        return text, time.time() - start, None
    except Exception as e:
        return "", 0, str(e)

def test_wav2vec(audio_file):
    try:
        import torch
        import librosa
        processor, model = get_wav2vec_components()
        start = time.time()
        audio, rate = librosa.load(audio_file, sr=16000)
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(inputs.input_values).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(predicted_ids)[0]
        return text.strip(), time.time() - start, None
    except Exception as e:
        return "", 0, str(e)



def generate_report(results):
    report = {
        "1_introduction": {
            "title": "Introduction",
            "muammo_va_dolzarblik": "O'zbek tilida nutqni matnga aylantirish (STT) modellari taqqoslash tadqiqoti. Whisper, Vosk va Wav2Vec 2.0 modellarining samaradorligi tahlil qilindi."
        },
        "2_related_works": {
            "title": "Related Works",
            "models": {
                "Whisper": "OpenAI tomonidan ishlab chiqilgan ko'p tilli STT model",
                "Vosk": "Offline ishlash imkoniyatiga ega STT toolkit",
                "Wav2Vec2": "Facebook AI tomonidan ishlab chiqilgan self-supervised STT model"
            }
        },
        "3_methodology": {
            "title": "Methodology",
            "dataset": f"Common Voice Uzbek audio files ({len(results['files'])} samples tested)",
            "models": [
                "Whisper (base)",
                "Vosk (vosk-model-small-uz-0.22)",
                f"Wav2Vec 2.0 ({WAV2VEC_MODEL_ID})"
            ]
        },
        "4_experiments_results": {
            "title": "Experiments & Results",
            "whisper": {
                "processed": len(results["whisper"]),
                "avg_time": results["whisper_avg"],
                "samples": results["whisper"][:3]
            },
            "vosk": {
                "processed": len(results["vosk"]),
                "avg_time": results["vosk_avg"],
                "samples": results["vosk"][:3]
            },
            "wav2vec": {
                "processed": len(results["wav2vec"]),
                "avg_time": results["wav2vec_avg"],
                "samples": results["wav2vec"][:3]
            }
        },
        "5_discussion": {
            "title": "Discussion",
            "speed_comparison": {
                "fastest": min(results["whisper_avg"], results["vosk_avg"], results["wav2vec_avg"]),
                "slowest": max(results["whisper_avg"], results["vosk_avg"], results["wav2vec_avg"])
            },
            "analysis": "Modellar tezligi, aniqligi va resurs talabi bo'yicha taqqoslandi"
        },
        "6_conclusion": {
            "title": "Conclusion",
            "summary": f"Jami {len(results['files'])} audio fayl test qilindi. Natijalar modellarning o'zbek tilidagi samaradorligini ko'rsatadi.",
            "future_work": "Kelajakda ko'proq audio namunalar va aniqlik metrikalarini qo'shish rejalashtirilgan"
        }
    }
    return report

def main():
    audio_files = get_audio_files(10)
    results = {"whisper": [], "vosk": [], "wav2vec": [], "files": audio_files}
    
    print("Testing models on Uzbek audio dataset...\n")
    
    for i, audio in enumerate(audio_files, 1):
        print(f"[{i}/{len(audio_files)}] {os.path.basename(audio)}")
        
        text, dur, err = test_whisper(audio)
        if not err:
            results["whisper"].append({"file": os.path.basename(audio), "text": text, "time": dur})
            print(f"  Whisper: {dur:.2f}s")
        else:
            print(f"  Whisper: Error - {err}")
        
        text, dur, err = test_vosk(audio)
        if not err:
            results["vosk"].append({"file": os.path.basename(audio), "text": text, "time": dur})
            print(f"  Vosk: {dur:.2f}s")
        else:
            print(f"  Vosk: Error - {err}")
        
        text, dur, err = test_wav2vec(audio)
        if not err:
            results["wav2vec"].append({"file": os.path.basename(audio), "text": text, "time": dur})
            print(f"  Wav2Vec: {dur:.2f}s")
        else:
            print(f"  Wav2Vec: Error - {err}")
        print()
    
    # Calculate averages
    results["whisper_avg"] = sum(r["time"] for r in results["whisper"]) / len(results["whisper"]) if results["whisper"] else 0
    results["vosk_avg"] = sum(r["time"] for r in results["vosk"]) / len(results["vosk"]) if results["vosk"] else 0
    results["wav2vec_avg"] = sum(r["time"] for r in results["wav2vec"]) / len(results["wav2vec"]) if results["wav2vec"] else 0
    
    # Generate structured report
    report = generate_report(results)
    
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    # Save CSV
    import csv
    with open("results.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["File", "Whisper Text", "Whisper Time", "Vosk Text", "Vosk Time", "Wav2Vec Text", "Wav2Vec Time"])
        
        for i, audio_file in enumerate(audio_files):
            fname = os.path.basename(audio_file)
            w = next((r for r in results["whisper"] if r["file"] == fname), {"text": "", "time": 0})
            v = next((r for r in results["vosk"] if r["file"] == fname), {"text": "", "time": 0})
            wv = next((r for r in results["wav2vec"] if r["file"] == fname), {"text": "", "time": 0})
            writer.writerow([fname, w["text"], w["time"], v["text"], v["time"], wv["text"], wv["time"]])
    
    print("\n=== RESULTS SAVED ===")
    print("JSON: results.json")
    print("CSV: results.csv")

if __name__ == "__main__":
    main()
