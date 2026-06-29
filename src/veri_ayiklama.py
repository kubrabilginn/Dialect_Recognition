import os
import shutil
import torch
import librosa
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor

# Model ayarları
model_name = "facebook/wav2vec2-large-xlsr-53"
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)

def ai_ile_kesin_ayikla():
    base_path = "/Users/kub/Desktop/BitirmeTezi_VeriSeti"
    processed_path = os.path.join(base_path, "Processed")
    filtered_path = os.path.join(base_path, "Filtered_AI_Istanbul")
    
    os.makedirs(filtered_path, exist_ok=True)

    print("--- AI Filtreleme Gerçek Skorlarla Başlıyor ---")

    for sehir in os.listdir(processed_path):
        sehir_yolu = os.path.join(processed_path, sehir)
        if not os.path.isdir(sehir_yolu): continue
        
        os.makedirs(os.path.join(filtered_path, sehir), exist_ok=True)
        print(f"\n> {sehir} işleniyor...")

        for dosya in os.listdir(sehir_yolu):
            if dosya.endswith(".wav"):
                yol = os.path.join(sehir_yolu, dosya)
                try:
                    speech, sr = librosa.load(yol, sr=16000)
                    inputs = feature_extractor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
                    
                    with torch.no_grad():
                        logits = model(**inputs).logits
                    
                    confidence = torch.max(logits).item()
                    
                    # YENİ EŞİK: 0.04 ve üzeri olanları 'Standart Türkçe' şüphelisi olarak taşı
                    if confidence >= 0.04: 
                        shutil.move(yol, os.path.join(filtered_path, sehir, dosya))
                        print(f"✅ Taşındı (Skor: {confidence:.2f}): {dosya}")
                    else:
                        print(f"   [Kaldı] (Skor: {confidence:.2f}): {dosya}")

                except Exception as e:
                    print(f"Hata: {dosya} -> {e}")

    print("\n--- İşlem Tamam! ---")

if __name__ == "__main__":
    ai_ile_kesin_ayikla()