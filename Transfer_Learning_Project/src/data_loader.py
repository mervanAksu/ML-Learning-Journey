from cgi import test
import tensorflow as tf
import os
import zipfile
from tensorflow.keras.utils import get_file

class FoodDataLoader:
    def __init__(self, data_dir, image_shape=(224, 224), batch_size=32, seed=42):
        # Genelde 224x224 piksel gelir resimler
        self.IMAGE_SHAPE = image_shape
        self.BATCH_SIZE = batch_size
        # Verinin indirileceği klasör
        self.data_dir = data_dir
        self.SEED = seed

    def download_data(self):
        """
            Veriyi hazırlar:
            1) Eğer data_dir içinde train/test varsa dokunmaz
            2) Eğer proje içinde pizza_steak.zip varsa onu extract eder (internetsiz)
            3) Yoksa internetten indirip extract eder
        """

        train_dir = os.path.join(self.data_dir, "train")
        test_dir = os.path.join(self.data_dir, "test")

        if os.path.isdir(train_dir) and os.path.isdir(train_dir):
            print("-> Dataset zaten mevcut. İndirme/extract atlandı.")
            return
        
        print("-> Veri seti indiriliyor...")

        # Google'ın sunucusundan örnek veriyi çeker
        url = "https://storage.googleapis.com/ztm_tf_course/food_vision/pizza_steak.zip"
        zip_name = "pizza_steak.zip"

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.abspath(os.path.join(base_dir, ".."))
        local_zip_path = os.path.join(project_root, zip_name)

        path_to_zip = None

        if os.path.exists(local_zip_path):
            path_to_zip = local_zip_path
            print(f"-> Lokal zip bulundu: {path_to_zip}")

        else:
            print("-> Lokal zip bulunamadı. İnternetten indiriliyor...")
            path_to_zip = tf.keras.utils.get_file(
                zip_name,
                origin = url,
                extract = False,
                cache_dir = ".",
                cache_subdir = "."
            )
        print("-> Zipten çıkarılıyor...")

        try:
            with zipfile.ZipFile(path_to_zip, "r") as zip_ref:
                zip_ref.extractall(project_root) # pizza_steak klasörünü proje köküne çıkarır
            print("-> Başarıyla çıkarıldı.")
        except PermissionError:
            print("HATA: Klasöre yazma izni yok!")
        except Exception as e:
            print(f"Beklenmedik bir hata! {e}")

    def create_datasets(self, use_prefetch: bool = False):
        """Klasördeki verileri tensorflow veri setine dönüştürür"""

        train_dir = os.path.join(self.data_dir, "train")
        test_dir = os.path.join(self.data_dir, "test")

        if not os.path.isdir(train_dir):
            raise FileNotFoundError(f"Eğitim klasörü bulunamadı: {train_dir}")
        if not os.path.isdir(test_dir):
            raise FileNotFoundError(f"Test klasörü bulunamadı: {test_dir}")
        
        print("-> Eğitim verisi yükleniyor...")

        train_data = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size = self.IMAGE_SHAPE,
            batch_size = self.BATCH_SIZE,
            label_mode = "categorical", # Pizza mı Steak mi? (one-hot encoding)
            shuffle = True,
            seed = self.SEED,
            validation_split = 0.2,
            subset = "training"
        )

        val_data = tf.keras.utils.image_dataset_from_directory(
            train_dir,
            image_size = self.IMAGE_SHAPE,
            batch_size = self.BATCH_SIZE,
            label_mode = "categorical", # Pizza mı Steak mi? (one-hot encoding),
            shuffle = True,
            seed = self.SEED,
            validation_split = 0.2,
            subset = "validation"
        )
        print("-> Test verisi yükleniyor...")

        test_data = tf.keras.utils.image_dataset_from_directory(
            test_dir,
            image_size = self.IMAGE_SHAPE,
            batch_size = self.BATCH_SIZE,
            label_mode = "categorical",
            shuffle = False
        )

        # PERFORMANS(opsiyonel)
        if use_prefetch:
            AUTOTUNE = tf.data.AUTOTUNE
            train_data = train_data.cache().prefetch(AUTOTUNE)
            test_data = test_data.cache().prefetch(AUTOTUNE)
            val_data = val_data.cache().prefetch(AUTOTUNE)

        class_names = train_data.class_names
        print(f"-> Sınıflar: {class_names}")

        return train_data, val_data, test_data, class_names