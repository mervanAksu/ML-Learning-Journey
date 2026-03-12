import tensorflow as tf
import os
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0 # Google's model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint # Checkpoint eklendi
from tensorflow.keras.applications.efficientnet import preprocess_input

class TransferModel:
    def __init__(self, input_shape=(224, 224, 3), num_classes=2):
        #Model Ayarları

        self.input_shape = input_shape
        self.num_classes = num_classes # pizza ve steak

        # include_top=False: En tepedeki 1000 sınıflık karar katmanını at, sadece "gözleri" al.
        # weights='imagenet': Önceden öğrenilmiş ağırlıkları (bilgiyi) indir.
        base_model = EfficientNetB0(include_top=False, weights='imagenet', input_shape=self.input_shape)

        # Eğitilmiş veriyi bir daha eğitmiyoruz.
        base_model.trainable = False

        # 3. Yeni modeli inşa et.
        inputs = tf.keras.Input(shape=self.input_shape)

        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
        ], name = "augmentation")

        x = data_augmentation(inputs)
        x = preprocess_input(x)
        
        # Base modeli çağır (training=False: BatchNormalization katmanları sabit kalsın)
        x = base_model(x, training=False)

        # Veriyi özetle 2D -> 1D
        x = layers.GlobalAveragePooling2D()(x)

        # Çıktı katmanı (Pizza ve Steak)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        # Modeli birleştir
        self.model = models.Model(inputs, outputs)

        # Derle
        self.model.compile(loss='categorical_crossentropy',
                           optimizer='adam',
                           metrics=['accuracy'])

    def train(self, train_data, val_data, epochs=5,
              checkpoint_path=os.path.join("outputs", "checkpoints", "best_model.keras"),
              final_model_path=os.path.join("outputs", "models", "pizza_steak_final.keras")):
        
        print(f"-> Eğitim başlıyor ({epochs} tur)...")
        print("-> NOT: Sadece son katman eğitilecek.")
        
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        os.makedirs(os.path.dirname(final_model_path), exist_ok=True)

        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
            ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, verbose=1)
        ]

        history = self.model.fit(train_data,
                       epochs=epochs,
                       validation_data=val_data,
                       callbacks=callbacks)
        print("-> Eğitim tamamlandı.")
        self.model.save(final_model_path)
        print(f"-> Final model kaydedildi: {final_model_path}")
        return history
    
    def save_model(self, filepath=os.path.join("outputs", "models", "pizza_steak_final.keras")):
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.mkdirs(dirpath, exist_ok=True)
        self.model.save(filepath)
        print(f"-> Model kaydedildi: {filepath}")

    def load_model_if_exists(self, filepath=os.path.join("outputs", "models", "pizza_steak_final.keras")):
        if os.path.exists(filepath):
            print(f"Kayıtlı model bulundu: {filepath}")
            print("-> Model yükleniyor...")

            try:
                self.model = models.load_model(filepath)
                print("-> Model başarıyla yüklendi.")
                return True
            except Exception as e:
                print(f"-> Model yüklenirken hata oluştu! {e}. Sıfırdan eğitilecek.")
                return False
        else:
            print(f"-> Kayıtlı model bulunamadı. Sıfırdan eğitilecek.")
            return False

    def evaluate(self, test_data):
        print("-> Performans ölçülüyor...")
        loss, acc = self.model.evaluate(test_data, verbose=0)

        print("-"*30)
        print(f"MODEL BAŞARISI: %{acc * 100:.2f}")
        print("-"*30)

    def predict_image(self, image_array, class_names):
        """Tek bir resim için tahmin yapar."""

        img_batch = tf.expand_dims(image_array, 0)
        predictions = self.model.predict(img_batch, verbose=0)
        predicted_idx = tf.argmax(predictions[0]).numpy()
        confidence = tf.reduce_max(predictions[0]).numpy()

        return class_names[predicted_idx], confidence

