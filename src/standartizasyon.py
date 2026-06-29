import os
from pydub import AudioSegment

def veri_setini_standardize_et(ana_dizin):
    kaynak_path = os.path.join(ana_dizin, "Processed_YEDEK")
    # Yeni isim: Dialect_Master_Set
    hedef_path = os.path.join(ana_dizin, "Dialect_Master_Set")
    
    os.makedirs(hedef_path, exist_ok=True)

    print("--- Veri Seti Standardizasyonu Başladı: Dialect_Master_Set ---")

    for sehir in os.listdir(kaynak_path):
        sehir_yolu = os.path.join(kaynak_path, sehir)
        if not os.path.isdir(sehir_yolu): continue
        
        yeni_sehir_yolu = os.path.join(hedef_path, sehir.lower())
        os.makedirs(yeni_sehir_yolu, exist_ok=True)
        
        print(f"\n> {sehir} işleniyor...")
        
        dosyalar = [f for f in os.listdir(sehir_yolu) if f.lower().endswith(('.wav', '.mp3'))]
        
        for i, dosya_adi in enumerate(dosyalar, start=1):
            yol = os.path.join(sehir_yolu, dosya_adi)
            try:
                ses = AudioSegment.from_file(yol)
                
                # Kuralları uyguluyoruz: 16kHz ve Mono
                ses = ses.set_frame_rate(16000).set_channels(1)
                
                durasyon = len(ses)
                if durasyon < 3000: continue # 3 sn altını ele
                if durasyon > 10000: ses = ses[:10000] # 10 sn üstünü kes
                
                yeni_isim = f"{sehir.lower()}_{i:03d}.wav"
                cikti_yolu = os.path.join(yeni_sehir_yolu, yeni_isim)
                
                ses.export(cikti_yolu, format="wav")
                
            except Exception as e:
                print(f"Hata: {dosya_adi} -> {e}")

    print(f"\n✅ İşlem Tamam! Verilerin '{hedef_path}' klasöründe toplandı.")

# Çalıştır
ana_yol = "/Users/kub/Desktop/BitirmeTezi_VeriSeti"
veri_setini_standardize_et(ana_yol)