import pandas as pd
import re # Regular expression
import nltk
from nltk.corpus import stopwords

class TextProcessor:
    def __init__(self):
        # Stopwords (etkisiz kelimeler) listesini indirelim
        # Bunu sadece bir sefer yapar
        print("-> NLTK kütüphanesi indiriliyor...")
        nltk.download('stopwords', quiet=True)
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """Tek bir metni alır temizler ve geri döndürür"""

        # 1. Hepsini küçük harfe çevirelim
        text = text.lower()

        # 2. Sadece harfleri tutalım. (noktalama ve sayıları silelim)
        text = re.sub(r'[^a-z\s]', '', text)

        # 3. Stopwords temizliği
        words = text.split() # cümleyi kelimelere böl
        clean_words = [w for w in words if w not in self.stop_words]

        # kelimeleri tekrar birleştirip cümle yapalım
        return " ".join(clean_words)
    
    def process(self, df):
        print(f"Metin temizliği (Preprocessing) başladı.")
        df = df.copy()

        # Pandasın apply fonksiyonu ile tüm satırlara temizliği uygula
        # Bu işlem 2000 satır için biraz sürebilir
        df['clean_text'] = df['text'].apply(self.clean_text)


        # Orijinal kirli metni atabiliriz ama karşılaştırma için tutmak mantıklı olabilir.
        print("-> Metin temizliği tamamlandı.")
        return df
