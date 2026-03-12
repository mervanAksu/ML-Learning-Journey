import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

class BBCNewsModel:
    def __init__(self):
        # --- GÜÇLENDİRİLMİŞ AYARLAR ---
        self.vocab_size = 10000    
        self.embedding_dim = 128   # 16 çok azdı, 128 yaptık.
        self.max_length = 200      # Cümleleri biraz daha uzun tutalım
        self.tokenizer = Tokenizer(num_words=self.vocab_size, oov_token="<OOV>")
        self.label_encoder = LabelEncoder()
        
        # --- MİMARİ: MAX POOLING (Anahtar Kelime Avcısı) ---
        self.model = tf.keras.Sequential([
            tf.keras.layers.Embedding(self.vocab_size, self.embedding_dim, input_length=self.max_length),
            
            # Aşırı ezberlemeyi önlemek için Dropout
            tf.keras.layers.Dropout(0.5),
            
            # GlobalMaxPooling1D: Cümledeki "en önemli" sinyali yakalar.
            # AveragePooling her şeyi bulamaç yapıyordu, bu ise keskin nişancıdır.
            tf.keras.layers.GlobalMaxPooling1D(),
            
            tf.keras.layers.Dense(24, activation='relu'),
            tf.keras.layers.Dropout(0.2), # Bir güvenlik önlemi daha
            tf.keras.layers.Dense(5, activation='softmax')
        ])
        
        # Learning Rate'i biraz agresif başlatalım
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        self.model.compile(loss='sparse_categorical_crossentropy', optimizer=optimizer, metrics=['accuracy'])
        
        self.X_test_padded = None
        self.y_test_encoded = None

    def train(self, df, epochs=30):
        print("-> Veri 'Max Pooling' mimarisi için hazırlanıyor...")
        
        # Veriyi Karıştır
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        X = df['clean_text'].values
        y = df['category'].values
        
        # Etiketleri Dönüştür
        y_encoded = self.label_encoder.fit_transform(y)
        
        # Hangi sayı hangi kategori? (Bunu görelim)
        print(f"-> Kategori Haritası: {dict(zip(self.label_encoder.classes_, self.label_encoder.transform(self.label_encoder.classes_)))}")
        
        self.tokenizer.fit_on_texts(X)
        sequences = self.tokenizer.texts_to_sequences(X)
        padded = pad_sequences(sequences, maxlen=self.max_length, padding='post', truncating='post')
        
        X_train, X_val, y_train, y_val = train_test_split(padded, y_encoded, test_size=0.2, random_state=42)
        
        self.X_test_padded = X_val
        self.y_test_encoded = y_val
        
        # Early Stopping
        callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        print(f"-> Eğitim başlıyor ({epochs} tur)...")
        history = self.model.fit(X_train, y_train, 
                       epochs=epochs, 
                       validation_data=(X_val, y_val),
                       callbacks=[callback],
                       batch_size=32,
                       verbose=1)
        print("-> Eğitim tamamlandı.")

    def evaluate(self):
        if self.X_test_padded is None: return
        loss, accuracy = self.model.evaluate(self.X_test_padded, self.y_test_encoded, verbose=0)
        print("-" * 30)
        print(f"MODEL BAŞARISI: %{accuracy * 100:.2f}")
        print("-" * 30)

    def predict_category(self, text):
        seq = self.tokenizer.texts_to_sequences([text])
        padded = pad_sequences(seq, maxlen=self.max_length, padding='post', truncating='post')
        prediction = self.model.predict(padded, verbose=0)
        class_index = np.argmax(prediction)
        
        # Olasılıkları da görelim (Debug için)
        # print(f"Olasılıklar: {prediction}") 
        
        return self.label_encoder.inverse_transform([class_index])[0]