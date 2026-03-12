from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

class CarPriceModel:
    def __init__(self):
        #Regresyon modeli kuruyoruz burda
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.X_test = None
        self.y_test = None
    
    def train(self, df):
        print("Model eğitimi başlıyor...")
        
        #Hedefimiz: Selling Price 
        X = df.drop('Selling_Price', axis=1)
        y = df['Selling_Price']

        X_train, self.X_test, y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        self.model.fit(X_train, y_train)
        print("->Model eğitimi tamamlandı.")

    def evaluate(self):
        y_pred = self.model.predict(self.X_test)

        #Başarı metrikleri
        r2 = r2_score(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)

        print("-" * 30)
        print(f"MODEL PERFORMANSI:")
        print(f"R2 Skoru (Başarı Skoru): %{r2 * 100:.2f} (100 üzerinden)")
        print(f"Ortalama Mutlak Hata (MAE): {mae:.2f} birim")
        print("-" * 30)

    def predict_price(self, input_data):
        return self.model.predict(input_data)

