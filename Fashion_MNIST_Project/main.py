from src.data_loader import FashionMNISTDataLoader
from src.visualization import Visualizer
from src.preprocessing import ImagePreprocessor
from src.model import FashionMNISTModel
import numpy as np
import os

def main():
    print("=== FASHION MNIST PROJESİ ===")

    # 1. Veri yükle
    loader = FashionMNISTDataLoader()
    (x_train, y_train), (x_test, y_test), class_names = loader.load_data()

    # 2. Rastgele örnekler gör
    # Program çalışınca  bir pencere açılacak, onu kapatınca kod devam eder.
    # visualizer = Visualizer()
    # visualizer.show_random_images(x_train, y_train, class_names)

    # 3. Veriyi normalize et
    preprocessor = ImagePreprocessor()
    x_train, x_test = preprocessor.normalize(x_train, x_test)

    # CNN için veriyi 4. boyuta genişletiyoruz(28, 28, 1)
    # -1: Adet sayısını sen hesapla demek
    print("-> Veri CNN için genişletiliyor (28x28x1)...")
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    # 4. Modeli kur ve eğit
    model_agent = FashionMNISTModel()
    MODEL_DOSYASI = "kiyafet_beyni_cnn.h5" # modelimizin dosya adı

    # Önce yüklemeyi dene
    basarili_yukleme = model_agent.load_model_if_exists(MODEL_DOSYASI)

    if not basarili_yukleme:
        # Yükleyemediysen (dosya yoksa) eğit ve kaydet
        model_agent.train(x_train, y_train, epochs = 50)
        model_agent.save_model(MODEL_DOSYASI)

    # 5. Performansı test et
    # Eğitimde hiç görmediği 10.000 resimle sınav yapıyoruz
    model_agent.evaluate(x_test, y_test)


    # CONFUSİON MATRİX ÇİZİMİ
 #   print("-> Hata analizi başlıyor...")
    # tüm test seti için tahminleri alalım
  #  predictions = model_agent.model.predict(x_test)
   # y_pred_classes = np.argmax(predictions, axis = 1)

    #visualizer.plot_confusion_matrix(y_test, y_pred_classes, class_names)

    # 6. Canlı tahmin senaryosu
    print("\n" + "="*30)
    print("-> CANLI TEST (Test setinden rastgele bir resim): ")
    print("="*30)

    # Test setinden rastgele bir resim seçelim
    idx = np.random.randint(0, len(x_test))
    test_image = x_test[idx]
    true_label_index = y_test[idx]
    true_label_name = class_names[true_label_index]

    # Model'e soralım
    predictions = model_agent.predict_image(test_image)
    # En yüksek olasılığa sahip indexi bul
    predicted_index = np.argmax(predictions)
    predicted_name = class_names[predicted_index]

    print(f"Seçilen Resim İndeksi: {idx}")
    print(f"Gerçek Etiket: {true_label_name.upper()}")
    print(f"Model Tahmini: {predicted_name.upper()}")

    if true_label_index == predicted_index:
        print("SONUÇ: ✅ BAŞARILI")

    else:
        print("SONUÇ: ❌ HATALI.")
    
    print("="*30)

if __name__ == "__main__":
    main()