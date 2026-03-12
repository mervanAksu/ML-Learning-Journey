from src.data_loader import CarDataLoader
from src.preprocessing import CarPreprocessor
from src.model import CarPriceModel
import pandas as pd

def main():
    print("=== ARAÇ FİYAT TAHMİN SİSTEMİ(REGRESYON) ===")

    #1. Veri Yükleme
    loader = CarDataLoader()
    raw_df = loader.load_data()

    if raw_df is None: return # Hata varsa dur

    #2. Veriyi işle
    preprocessor = CarPreprocessor()
    clean_df = preprocessor.process(raw_df)

    #3. Modeli Eğit
    model_agent = CarPriceModel()
    model_agent.train(clean_df)
    model_agent.evaluate()

    # 4. SENARYO TESTİ: Hayali bir araba oluşturalım
    # Diyelim ki elimizde şöyle bir araba var:
    # 2015 Model (3 yaşında diyelim), Sıfır fiyatı 403850, 6900 KM yapmış, Dizel, Manuel vites

    print("\n" + "="*30)
    print("-> SENARYO: ÖRNEK FİYAT TAHMİNİ")
    print("="*30)

    # Modelin eğitimden sonra beklediği sütun sırasına uygun veri hazırlamalıyız.
    # Bunun için clean_df'den bir kopya alıp içini boşaltmak pratik bir yöntemdir.
    sample_data = clean_df.iloc[0:1].drop('Selling_Price', axis=1).copy()

    # Değerleri manuel girelim
    sifir_fiyat = 403850 # TL cinsinden
    km = 45000
    yas = 3
    ilk_sahibi = 0

    sample_data['Present_Price'] = sifir_fiyat # Sıfır fiyat (Birim: TL)
    sample_data['Kms_Driven'] = km
    sample_data['Owner'] = ilk_sahibi # İlk sahibi
    sample_data['Age'] = yas # 2015 model, 2018'de 3 yaşında

    # One-Hot Encoding sütunlarını ayarlayalım (Dikkatli olunmalı)
    # Dizel mi? Evet (Fuel_Type_Diesel = 1, Fuel_Type_Petrol = 0)
    # Manuel mi? Evet (Transmission_Manual = 1)
    # Satıcı Bireysel mi? Hayır, Galeri (Seller_Type_Individual = 0)

    # Tüm sütunları sıfırlayıp istediklerimizi 1 yapalım
    for col in sample_data.columns:
        if col not in ['Present_Price', 'Kms_Driven', 'Owner', 'Age']:
            sample_data[col] = 0

    yakit_tipi = "Dizel"
    vites_tipi = "Manuel"

    if 'Fuel_Type_Diesel' in sample_data.columns:
        sample_data['Fuel_Type_Diesel'] = 1
    
    if 'Transmission_Manual' in sample_data.columns:
        sample_data['Transmission_Manual'] = 1

    # --- KULLANICIYA RAPOR VERELİM ---
    print(f"Araç Özellikleri:")
    print(f"- Yaş: {yas}")
    print(f"- Kilometre: {km:,}")
    print(f"- Yakıt: {yakit_tipi}")
    print(f"- Vites: {vites_tipi}")
    print(f"- Sıfır Fiyatı: {sifir_fiyat:,.0f} TL")
    print("-" * 30)

    predicted_price = model_agent.predict_price(sample_data)
    print(f"Bu aracın tahmini satış fiyatı: {predicted_price[0]:.2f} ₺")

if __name__ == "__main__":
    main()