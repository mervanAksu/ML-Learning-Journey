import pandas as pd

class CarDataLoader:
    def __init__(self):
        # Github üzerinden çekeceğimiz veri setinin linki
        self.url = "https://raw.githubusercontent.com/amankharwal/Website-data/master/car%20data.csv"

    def load_data(self):
        print("Veri seti yükleniyor...")
        # Veri setini pandas DataFrame olarak yükleme
        try:
            df = pd.read_csv(self.url)
            print(f"->Veri seti başarıyla yüklendi. Toplam {len(df)} kayıt var.")
            return df
        except Exception as e:
            print(f"->Veri seti yüklenirken hata oluştu: {e}")
            return None