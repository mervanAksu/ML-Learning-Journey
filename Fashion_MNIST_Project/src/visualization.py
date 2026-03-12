import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

class Visualizer:
    def show_random_images(self, images, labels, class_names, count = 5):
        """Verilen setten 'count' adet rastgele resmi gösterir."""
        print(f"-> {count} adet rastgele resim gösteriliyor...")

        plt.figure(figsize=(10, 2))

        for i in range(count):
            # Rastgele bir indeks seç
            idx = np.random.randint(0, len(images))

            # Yan yana çizim yapmak için subplot oluştur
            plt.subplot(1, count, i + 1)

            # Resim çizme komutu. cmap='gray' ile gri tonlama yapıyoruz.
            plt.imshow(images[idx], cmap='gray')

            # Altına ismini yazalım
            label_index = labels[idx]
            plt.title(class_names[label_index])

            # Eksenleri (x, y sayılarını) kapatalım, güzel görünmesi için
            plt.axis('off')

        plt.show() # Pencereyi göster

    def plot_confusion_matrix(self, y_true, y_pred_classes, class_names):
        """HATALARI RENKLİ HARİTA OLARAK GÖSTERİR"""

        print("-> Confusion matrix çizdiriliyor...")

        cm = confusion_matrix(y_true, y_pred_classes)

        plt.figure(figsize=(10, 8))

        sns.heatmap(cm, annot=True, fmt = 'd', cmap='Blues',
                    xticklabels = class_names,
                    yticklabels = class_names)

        plt.xlabel('Tahmin edilen')
        plt.ylabel('Gerçek olan')
        plt.title('Model neleri karıştırıyor? ')
        plt.show()
