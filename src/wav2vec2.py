import os
import torch
import numpy as np
import evaluate
from datasets import load_dataset, Audio
from transformers import (
    Wav2Vec2FeatureExtractor, 
    Wav2Vec2ForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    set_seed
)

# Hataları önlemek için sabitleme
set_seed(42)

# 1. KESİN YOLLAR
# os.path.expanduser kullanarak Mac yolunu garantiye alıyoruz
existing_model_path = os.path.abspath("/Users/kub/Desktop/final_turkish_accent_model")
data_path = os.path.abspath("/Users/kub/Desktop/BitirmeTezi_VeriSeti/Final_Dataset")

if not os.path.exists(existing_model_path):
    print(f"❌ HATA: Model klasörü bulunamadı! Lütfen yolu kontrol et: {existing_model_path}")
    exit()

print("📊 Yeni veri seti yükleniyor...")
dataset = load_dataset("audiofolder", data_files={
    "train": f"{data_path}/train/**/*",
    "test": f"{data_path}/test/**/*"
})

# 2. ÖZELLİK ÇIKARICI (Doğrudan sınıf ismiyle)
print(f"📦 Feature Extractor yükleniyor...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
    existing_model_path,
    local_files_only=True
)

dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

def preprocess_function(examples):
    audio_arrays = [x["array"] for x in examples["audio"]]
    inputs = feature_extractor(
        audio_arrays, 
        sampling_rate=16000, 
        max_length=128000, 
        truncation=True,
        padding="max_length"
    )
    return inputs

print("🪄 Veriler ön işleniyor...")
encoded_dataset = dataset.map(preprocess_function, remove_columns=["audio"], batched=True)

# 3. MEVCUT MODELİ YÜKLE (Doğrudan sınıf ismiyle)
print(f"🧠 Model yerel diskten yükleniyor...")
model = Wav2Vec2ForSequenceClassification.from_pretrained(
    existing_model_path,
    local_files_only=True
).to("mps")

# 4. METRİKLER
accuracy_metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions = np.argmax(eval_pred.predictions, axis=1)
    return accuracy_metric.compute(predictions=predictions, references=eval_pred.label_ids)

training_args = TrainingArguments(
    output_dir="./turkish_accent_model_v2",
    eval_strategy="epoch",
    save_strategy="no",         # <--- Eğitim sırasında sürekli kaydetme, yer yemesin!
    learning_rate=1e-5,
    num_train_epochs=5, 
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    logging_steps=10,
    seed=42
)

# 6. TRAINER
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
    processing_class=feature_extractor,
    compute_metrics=compute_metrics,
)

print("\n🚀 İkinci aşama eğitim (Fine-Tuning) başlıyor. Hedefimiz %90+ başarı!")
trainer.train()

# 7. FİNAL KAYIT
final_save_path = os.path.abspath("/Users/kub/final_turkish_accent_model_v2")
trainer.save_model(final_save_path)
feature_extractor.save_pretrained(final_save_path)
print(f"✅ Efsanevi sonuç! Yeni model buraya kaydedildi: {final_save_path}")