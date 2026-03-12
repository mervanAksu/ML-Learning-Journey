import seaborn as sns
import pandas as pd

class TitanicDataLoader:
    """Veri yükleme işlemlerini yöneten sınıf."""
    
    def __init__(self):
        # İleride veri yolu (path) buraya parametre olarak gelebilir
        self.dataset_name = 'titanic'

    def load_data(self):
        print(f"-> '{self.dataset_name}' veri seti yükleniyor...")

        # Veri setini yükledik. Bu veriler çok büyük olduğu için sonradan işimize yarayan sütunları seçtik.
        df = sns.load_dataset(self.dataset_name)
        # Sadece ilgili sütunları alalım
        df = df[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked', 'survived']]

        print(f"-> Veri seti yüklendi. Toplam kayıt sayısı: {len(df)}")

        return df