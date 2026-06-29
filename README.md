# Dialect Recognition

This repository contains the graduation thesis project for Computer Engineering at Osmaniye Korkut Ata University. The system automatically classifies Turkish regional dialects from raw audio waveforms using state-of-the-art Self-Supervised Learning.

## 🚀 Key Features
- **Core Architecture:** Pre-trained Wav2Vec 2.0 fine-tuned on Turkish dialects.
- **Target Regions:** Aydın, Edirne, Hatay, and Rize.
- **Data Augmentation:** Time Stretching, Pitch Shifting, and White Noise Injection to prevent overfitting.
- **Performance:** Achieved **91.00% Overall Accuracy** on 183 independent test samples.

## 📊 Dataset & Preprocessing
All audio files were standardized using `librosa` to:
- **Sampling Rate:** 16,000 Hz
- **Channels:** Mono
- **Format:** 16-bit PCM WAV

## 📈 Model Performance
The final model evaluated with the following results:

| Region | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Aydın** | 0.90 | 0.84 | 0.87 | 45 |
| **Edirne** | 0.88 | 0.93 | 0.91 | 46 |
| **Hatay** | 0.89 | 0.91 | 0.90 | 43 |
| **Rize** | 0.96 | 0.94 | 0.95 | 49 |
| **Accuracy** | | | **0.91** | **183** |

## 🛠️ Tech Stack
- **Language:** Python 3
- **Framework:** PyTorch, Hugging Face Transformers
- **Audio Processing:** Librosa, SoundFile
- **Metrics:** Scikit-learn
