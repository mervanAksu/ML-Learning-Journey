import pandas as pd
import io
import requests

class BBCDataLoader:
    def __init__(self):
        self.base_url = "https://raw.githubusercontent.com/susanli2016/PyCon-Canada-2019-NLP-Tutorial/master/bbc-text.csv"

    def load_data(self):
        print(f"Haber verileri internetten çekiliyor.")
        try:
            # Bazen direkt linklerde SSL hatası olabiliyor, o yüzden requests ile çekip okumak daha güvenli
            s = requests.get(self.base_url).content
            df = pd.read_csv(io.StringIO(s.decode('utf-8')))

            print(f"Haber verileri başarıyla yüklendi. Toplam kayıt sayısı: {len(df)}")
            print(f"Kategoriler: {df['category'].unique()}")
            return df
        except Exception as e:
            print(f"Veri yüklenirken hata oluştu: {e}")
            return None