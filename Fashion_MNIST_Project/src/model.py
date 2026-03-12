from tabnanny import verbose
import tensorflow as tf
import os
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

class FashionMNISTModel:
    def __init__(self):
        # Model mimarisi
        self.model = tf.keras.Sequential([
            # 1. GÖZ (Conv2D): 32 farklı filtre ile kenarları/köşeleri yakala
            # input_shape=(28, 28, 1) -> Resmin yeni boyutu
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28,28,1)),

            # 2. ODAKLANMA (MaxPooling): Resmi küçült, detaylarda boğulma (Özet çıkar)
            tf.keras.layers.MaxPooling2D(2, 2),

            # 3. İKİNCİ GÖZ (Conv2D): Daha karmaşık şekilleri (düğme, yaka) gör
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D(2, 2),

            # Karar mekanizması
            tf.keras.layers.Flatten(), # Artık özellikleri düzleştirebiliriz.
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dense(10, activation='softmax')
        ])

        # Modeli derleme
        # optimizer = 'adam': en iyi performansı sağlayan optimizasyon algoritması
        # loss: Hata hesaplama yöntemi (sparse_categorical_crossentropy: sınıflandırma için standarttır)
        # metrics: Başarı ölçümü (accuracy: doğru tahmin oranı)
        self.model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    def train(self, x_train, y_train, epochs=50, save_path="kiyafet_beyni.h5"):
        print(f"-> Model eğitiliyor. Maksimum {epochs} tur...")

        # AJAN 1: ERKEN DURDURMA
        # monitor= 'val_loss': Hata oranını takip et
        # patience = 5: Hata düşmezse 5 tur daha sabret, hala düşmezse bitir.
        # restore_best_weights=True: Eğitim bittiğinde en son hali değil, EN İYİ hali yükle.
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)

        # AJAN 2: EN İYİYİ KAYDETME(Checkpoint)
        # save_best_only=True: Sadece rekor kırılırsa dosyayı güncelle
        checkpoint = ModelCheckpoint(save_path, monitor='val_loss', save_best_only=True, verbose=1)

        # EĞİTİMİ BAŞLAT
        # validation_split=0.2: Verinin %20'sini kendine "sınav" (validation) olarak ayır.
        # Ajanlar bu sınav sonucuna bakarak karar verecek.
        self.model.fit(x_train, y_train,
                       epochs=epochs,
                       validation_split=0.2, #kritik nokta: doğrulama verisi ayırıyoruz
                       callbacks=[early_stop, checkpoint]) #ajanları sahaya sürüyoruz
        print("-> Eğitim tamamlandı (veya erken durduruldu).")

    def evaluate(self, x_test, y_test):
        print("-> Test verisi ile performans ölçülüyor")

        test_loss, test_acc = self.model.evaluate(x_test, y_test, verbose=2)
        print(f"Model Başarısı: %{test_acc * 100:.2f}")

    def predict_image(self, image):
        # Tek bir resim tahmin ederken boyutunu (1, 28, 28) yapmalıyız.
        img_batch = tf.expand_dims(image, 0)
        predictions = self.model.predict(img_batch)
        return predictions[0] # Olasılık listesini döndürür
        

    def save_model(self, filepath="modelim.h5"):
        """ EĞİTİLMİŞ MODELİ AĞIRLIKLARINI DOSYAYA KAYDEDER """

        self.model.save(filepath)
        print(f"Model başarıyla {filepath} dosyasına kaydedildi. 💾")

    def load_model_if_exists(self, filepath="modelim.h5"):
        """ EĞER DOSYA VARSA MODELİ YÜKLER, YOKSA FALSE DÖNER """

        if os.path.exists(filepath):
            print(f"Kayıtlı model bulundu: '{filepath}'")
            print("-> Model yükleniyor... ⏳")

            # Kayıtlı beyni mevcut modelin üzerine yüklüyoruz
            self.model = tf.keras.models.load_model(filepath)
            print(f"Model başarıyla yüklendi. Eğitim yapmaya gerek yok.")

            return True
        else:
            print(f"Kayıtlı model bulunamadı ({filepath}). Sıfırdan eğitilecek.")
            return False

