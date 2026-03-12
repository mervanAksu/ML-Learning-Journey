from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

class TitanicModel:
    def __init__(self, n_estimators=100, max_depth=6):
        # Modelin ayarlarını (Hyperparameters) sınıf kurulurken alıyoruz
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, 
            max_depth=max_depth, 
            random_state=42
        )
        self.X_test = None
        self.y_test = None

    def train(self, df):
        """Modeli eğitir."""
        print("-> Eğitim süreci başladı...")
        
        X = df.drop('survived', axis=1) # Modelin tahmin yapmak için kullanacağı ipuçları. Drop ile birlikte survived sütununu çıkarıyoruz. Çünkü zaten onü tahmin edeceğiz. Ve model ona bakarak kopya çekmemeli.
        y = df['survived']  # Hedef değişkenimiz (Survived sütunu)
        
        # Veriyi böl ve sınıfın hafızasına (self) kaydet
        X_train, self.X_test, y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train) # X_train verilerine bakar sonra y_train cevabına bakar ve aralarındaki ilişkiyi öğrenir. Bunların hepsini binlerce satır için yaptıktan sonra arka planda matematiksel bir denklem(katsayılar) oluşturur. 

        print("-> Model başarıyla eğitildi.")

    def evaluate(self):
        """Modelin başarısını ölçer."""
        if self.X_test is None:
            print("Hata: Model henüz eğitilmedi veya test verisi yok!")
            return

        y_pred = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test, y_pred)
        
        print("-" * 30)
        print(f"OOP MODEL BAŞARISI: %{acc * 100:.2f}")
        print("-" * 30)
        print(confusion_matrix(self.y_test, y_pred))

    def predict_single(self, input_data):
        """Tek bir veri için tahmin yapar (Örn: Jack)."""
        return self.model.predict(input_data)