


class ImagePreprocessor:
    def normalize(self, x_train, x_test):
        print("-> Resimler 0-1 arasında normalize ediliyor...")

        # Sayıları ondalıklı yapıp 255'e bölüyoruz.
        x_train_norm = x_train.astype('float32') / 255.0
        x_test_norm = x_test.astype('float32') / 255.0

        print("-> Normalizasyon tamamlandı.")
        return x_train_norm, x_test_norm