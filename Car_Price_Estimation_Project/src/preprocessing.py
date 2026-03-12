import pandas as pd

class CarPreprocessor:
    def __init__(self):
    
        self.categorical_columns = ['Fuel_Type', 'Seller_Type', 'Transmission', 'Brand']

    def process(self, df):
        print("Veri seti ön işleme tabi tutuluyor...")
        df = df.copy()

        # PARA BİRİMİ DÖNÜŞÜMÜ
        # 1 Rupee = 0.48 TL (2024 verisi)
        inr_to_tl_rate = 0.48
        conversion_factor = 100000 * inr_to_tl_rate

        # Hem Satış Fiyatını (Hedef) hem de güncel sıfır fiyatını (Özellik) çevirmeliyiz
        df['Selling_Price'] = df['Selling_Price'] * conversion_factor
        df['Present_Price'] = df['Present_Price'] * conversion_factor
        # ------------------------------------------

        #1. Marka Çıkarma(Feature Extraction)
        #Sadece ilk kelimeyi alıyoruz ve lower case yapıyoruz
        df['Brand'] = df['Car_Name'].apply(lambda x: x.split(' ')[0].lower())

        #Orijinal karmaşık isim sütunu atalım
        df = df.drop(['Car_Name'], axis=1)

        #2. Feature Engineering
        df['Current Year'] = 2018
        df['Age'] = df['Current Year'] - df['Year']
        df = df.drop(['Year', 'Current Year'], axis=1)

        #3. Encoding
        #Brand sütunu da artık burada sayıya dönüşüyor
        df = pd.get_dummies(df, columns=self.categorical_columns, drop_first=True)

        print(f"->Veri Temizlendi. Sütun Sayısı: {len(df.columns)}")
        return df
