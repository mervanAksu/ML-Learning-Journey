import pandas as pd

class TitanicPreprocessor:
    """Veri temizleme ve işleme sınıfı."""
    
    def __init__(self):
        # Hangi sütunların dummy değişkene çevrileceğini burada tanımlayabiliriz
        self.dummy_columns = ['sex', 'embarked']

    def process(self, df):
        print("-> Veri işleme (Preprocessing) başlatıldı...")
        
        # Orijinal veriyi bozmamak için kopyasını alalım
        df_processed = df.copy()
        
        # 1. Eksikleri Doldur
        # Not: Gerçek projelerde bu 'median' değeri __init__ içinde saklanmalıdır (State)
        df_processed['age'] = df_processed['age'].fillna(df_processed['age'].median())
        df_processed = df_processed.dropna()
        
        # 2. Encoding
        df_processed = pd.get_dummies(df_processed, columns=self.dummy_columns, drop_first=True)
        
        print("-> Veri işleme tamamlandı.")
        return df_processed