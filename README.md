# Speech-to-Text Models Comparison

## 1. Introduction

**Muammo va dolzarblik:**
O'zbek tilida nutqni matnga aylantirish (STT) modellari hali yetarli darajada tahlil qilinmagan. Ushbu tadqiqot Whisper, Vosk va Wav2Vec 2.0 modellarini o'zbek audio dataseti ustida taqqoslaydi.

## 2. Related Works

- OpenAI Whisper: Ko'p tilli STT model
- Vosk: Offline STT toolkit
- Wav2Vec 2.0: Facebook AI self-supervised learning model

## 3. Methodology

**Dataset:** Common Voice Uzbek audio files (~4000 samples)

**Modellar:**
- Whisper (base model)
- Vosk (vosk-model-small-uz-0.22)
- Wav2Vec 2.0 (xlsr-53)

## 4. Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Download Vosk Uzbek model
wget https://alphacephei.com/vosk/models/vosk-model-small-uz-0.22.zip
unzip vosk-model-small-uz-0.22.zip

# Run comparison
python main.py
```

## 5. Experiments & Results

Natijalar `results.json` faylida saqlanadi:
- Har bir model uchun transkripsiya vaqti
- Tanib olingan matn
- O'rtacha ishlash tezligi

## 6. Discussion

Tahlil:
- Aniqlik (accuracy)
- Tezlik (speed)
- Resurs talabi (resource usage)

## 7. Conclusion

Xulosa va kelajak ishlari results.json asosida chiqariladi.
