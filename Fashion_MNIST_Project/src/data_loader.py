import tensorflow as tf

class FashionMNISTDataLoader:
    def __init__(self):
        # 0'dan 9'a kadar olan sayıların ne anlama geldiği sınıfların isimleri
        self.class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
    
    def load_data(self):
        print("-> Fashion MNIST veri seti yükleniyor...")

        # Tensorflow'dan hazır veriyi çekiyoruz.
        # 2 parça veri döner. Eğitim seti(60000 adet) ve test seti(10000 adet)
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

        print("-> Veri seti yüklendi.")
        print(f"-> Eğitim seti: {X_train.shape} (60.000 resim, 28x28 piksel)")
        print(f"-> Test seti: {X_test.shape} (10.000 resim, 28x28 piksel)")

        return (X_train, y_train), (X_test, y_test), self.class_names
