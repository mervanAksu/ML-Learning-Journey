from src.data_loader import TitanicDataLoader
from src.preprocessing import TitanicPreprocessor
from src.model import TitanicModel
import pandas as pd

def main():
    print("=== TITANIC HAYATTA KALMA TAHMİN PROJESİ ===")
    
    # 1. ADIM: Nesneleri Başlat (Instantiation)
    loader_agent = TitanicDataLoader()
    cleaner_agent = TitanicPreprocessor()
    model_agent = TitanicModel(n_estimators=200, max_depth=8) # Model ayarlarını buradan verebiliriz!
    
    # 2. ADIM: İş Akışını Yönet
    raw_df = loader_agent.load_data()
    clean_df = cleaner_agent.process(raw_df)
    
    # Modeli eğit
    model_agent.train(clean_df)
    
    # Modeli test et
    model_agent.evaluate()
    
    # 3. ADIM: Senaryo Testi
    print("\n-> Başka biri:")
    jack_data = pd.DataFrame({
        'pclass': [3],
        'age': [28],
        'sibsp': [0],
        'parch': [0],
        'fare': [8.4583],
        'sex_male': [1],   
        'embarked_Q': [1],
        'embarked_S': [0],
    })
    
    prediction = model_agent.predict_single(jack_data)
    
    if prediction[0] == 0:
        print("Sonuç: Jack maalesef yine öldü.")
    else:
        print("Sonuç: Jack kurtuldu!")

if __name__ == "__main__":
    main()