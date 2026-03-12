from src.data_loader import BBCDataLoader
from src.preprocessing import TextProcessor
from src.model import BBCNewsModel

def main():
    print("=== BBC HABER SINIFLANDIRMA (DEEP LEARNING - LSTM)===")

    # 1. Veri yükle
    loader = BBCDataLoader()
    raw_df = loader.load_data()

    if raw_df is None: return

    # 2. Veriyi temizle
    preprocessor = TextProcessor()
    clean_df = preprocessor.process(raw_df)

    # 3. Modeli eğit
    model_agent = BBCNewsModel()
    model_agent.train(clean_df, epochs=30)

    # 4. Performansı ölç
    model_agent.evaluate()

    # 5. Test et
    print("\n" + "="*40)
    print("-> CANLI TEST: ")
    print("="*40)

    # Kendi yazdığımız haber başlıkları
    test_haberleri = ["It marks the latest step in a rapid rise for London-born Semenyo, who represents Ghana internationally through his father's heritage.", # Spor olması lazım
        "Apple announced a new iPhone with better battery life and processor.", # Teknoloji olması lazım
        "Stock markets crashed today after the new inflation report.", # İş Dünyası (Business) olması lazım
        "Internet blackout after huge Iran marches as supreme leader says protesters 'trying to please Trump'."] # Politika olması lazım
    
    for haber in test_haberleri:
        # Önce gelen veriyi temizlemeliyiz. Çünkü model temiz veriyle öğrendi.
        temiz_haber = preprocessor.clean_text(haber)
        tahmin = model_agent.predict_category(temiz_haber)

        print(f"HABER: {haber[:80]}...")
        print(f"Tahmin: {tahmin.upper()}")
        print("-"*20)



if __name__ == "__main__":
    main()

