import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report
import soundfile as sf
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

# 1. AYARLAR
model_path = "/Users/kub/final_turkish_accent_model_v2"
test_dir = "/Users/kub/Desktop/BitirmeTezi_VeriSeti/Final_Dataset/test"
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"📦 Yeni Model (v2) yükleniyor (Cihaz: {device.upper()})...")

# 2. MODEL VE FEATURE EXTRACTOR YÜKLE
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_path, local_files_only=True)
model = Wav2Vec2ForSequenceClassification.from_pretrained(model_path, local_files_only=True).to(device)
model.eval()

# Şehir listesini al
sehirler = sorted([d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))])
y_true, y_pred = [], []

print("🔍 %90.71 Doğruluk oranlı model test ediliyor...")

# 3. TAHMİN DÖNGÜSÜ
for sehir in sehirler:
    sehir_yolu = os.path.join(test_dir, sehir)
    dosyalar = [f for f in os.listdir(sehir_yolu) if f.endswith(".wav")]
    
    for dosya in tqdm(dosyalar, desc=f"Şehir: {sehir}"):
        dosya_yolu = os.path.join(sehir_yolu, dosya)
        
        try:
            # Sesi oku
            audio, sr = sf.read(dosya_yolu)
            if len(audio.shape) > 1: audio = np.mean(audio, axis=1)
            
            # Modele hazırla
            inputs = feature_extractor(audio, sampling_rate=16000, return_tensors="pt", padding=True).to(device)
            
            with torch.no_grad():
                logits = model(**inputs).logits
                predicted_id = torch.argmax(logits, dim=-1).item()
            
            y_true.append(sehir)
            y_pred.append(model.config.id2label[predicted_id])
            
        except Exception as e:
            print(f"\n⚠️ {dosya} okunurken hata: {e}")

# 4. RAPORLAMA VE GÖRSELLEŞTİRME
print("\n" + "="*40)
print("📊 MODEL v2 FİNAL PERFORMANS RAPORU")
print(classification_report(y_true, y_pred))

# Karmaşıklık Matrisi
cm = confusion_matrix(y_true, y_pred, labels=sehirler)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=sehirler, yticklabels=sehirler, cmap='Greens') # Yeni model, yeşil tema!
plt.xlabel('Tahmin Edilen Şehir')
plt.ylabel('Gerçek Şehir')
plt.title(f'Final Şive Sınıflandırma Matrisi (Başarı: %90.71)')

# Kaydet
plt.savefig("v2_final_performans_analizi.png")
print("\n✅ Yeni grafik 'v2_final_performans_analizi.png' olarak kaydedildi.")
plt.show()