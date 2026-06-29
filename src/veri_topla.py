import os
import shutil
import random

def guvenli_train_test_ayir():
    base_path = "/Users/kub/Desktop/BitirmeTezi_VeriSeti/Dialect_Master_Set"
    output_path = "/Users/kub/Desktop/BitirmeTezi_VeriSeti/Final_Dataset"
    
    sehirler = ["aydin", "edirne", "hatay", "rize"]
    
    for sehir in sehirler:
        sehir_yolu = os.path.join(base_path, sehir)
        tum_dosyalar = [f for f in os.listdir(sehir_yolu) if f.endswith('.wav')]
        
        # Orijinal ve Augmentation dosyalarını birbirinden ayır
        orijinaller = [f for f in tum_dosyalar if "_aug_" not in f]
        sentetikler = [f for f in tum_dosyalar if "_aug_" in f]
        
        # Orijinalleri karıştır ve %80/%20 böl
        random.shuffle(orijinaller)
        sinir = int(len(orijinaller) * 0.8)
        train_orijinal = orijinaller[:sinir]
        test_orijinal = orijinaller[sinir:]
        
        # Klasörleri oluştur
        train_hedef = os.path.join(output_path, "train", sehir)
        test_hedef = os.path.join(output_path, "test", sehir)
        os.makedirs(train_hedef, exist_ok=True)
        os.makedirs(test_hedef, exist_ok=True)
        
        # 1. Test Setini Kopyala (SADECE Orijinaller!)
        for f in test_orijinal:
            shutil.copy(os.path.join(sehir_yolu, f), os.path.join(test_hedef, f))
            
        # 2. Train Setini Kopyala (Orijinaller)
        for f in train_orijinal:
            shutil.copy(os.path.join(sehir_yolu, f), os.path.join(train_hedef, f))
            
        # 3. Sentetikleri (Augment) Sadece Train'e Yerleştir (Eğer ana dosyası Train'deyse)
        # Not: Eğer sızıntıyı %100 kesmek istiyorsan, test setine gidenlerin 
        # sentetik kopyalarını train setine bile sokmamak en sağlıklısıdır.
        # Bu kod sadece Train setine giden orijinal dosyaların türevlerini Train'e koyar.
        
        for f_aug in sentetikler:
            # Örnek: 'aydin_001_aug_001.wav' -> ana dosya: 'aydin_001.wav'
            ana_dosya_adi = f_aug.split('_aug_')[0] + ".wav"
            if ana_dosya_adi in train_orijinal:
                shutil.copy(os.path.join(sehir_yolu, f_aug), os.path.join(train_hedef, f_aug))

        print(f"✅ {sehir.upper()}: İşlem tamamlandı. Test seti tamamen orijinal dosyalardan oluşuyor.")

if __name__ == "__main__":
    guvenli_train_test_ayir()