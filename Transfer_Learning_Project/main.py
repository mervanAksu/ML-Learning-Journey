from src.data_loader import FoodDataLoader
from src.visualization import Visualizer
from src.model import TransferModel
import tensorflow as tf
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report

def main():
    print("===== TRANSFER LEARNING PROJESI =====")
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "pizza_steak")
    CHECKPOINT_PATH = os.path.join("outputs", "checkpoints", "best_model.keras")
    FINAL_MODEL_PATH = os.path.join("outputs", "models", "pizza_steak_final.keras")

    # 1. Veriyi indir
    loader = FoodDataLoader(DATA_DIR, image_shape=(224, 224), batch_size=32, seed=42)
    loader.download_data()

    train_data, val_data, test_data, class_names = loader.create_datasets()

    # Model eğitimi
    model_agent = TransferModel(input_shape=(224, 224, 3), num_classes=len(class_names))
    viz = Visualizer(os.path.join("outputs", "figures"))

    history = None
    is_loaded = model_agent.load_model_if_exists(FINAL_MODEL_PATH)

    if not is_loaded:
        # Eğitimi başlat
        history = model_agent.train(train_data, val_data, epochs=5, checkpoint_path=CHECKPOINT_PATH, final_model_path=FINAL_MODEL_PATH)
    
    if history is not None:
        viz.plot_history(history, name="run1")

    # Modelin yapısını gör
    model_agent.model.summary()

    
    # Değerlendirme
    model_agent.evaluate(test_data)

    print("\n==============================")
    print("-> CONFUSION MATRIX & RAPOR")
    print("==============================")

    y_true = []
    y_pred = []

    for x_batch, y_batch in test_data:
        preds = model_agent.model.predict(x_batch, verbose=0)
        y_true.extend(np.argmax(y_batch.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    cm = confusion_matrix(y_true, y_pred)

    print("Class names:", class_names)
    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=class_names
    ))

    # 4. CANLI TEST (Dataset'ten rastgele bir resim çekip soralım)
    print("\n" + "="*30)
    print("-> GÖRSEL TEST: ")

    one = test_data.unbatch().shuffle(1000, seed=np.random.randint(1_000_000)).batch(1).take(1)

    for images, labels in one:
        # ilk resmi al
        sample_img = images[0]
        true_label_index = np.argmax(labels[0])
        true_label = class_names[true_label_index]

        # Tahmin et
        pred_label, conf = model_agent.predict_image(sample_img, class_names)

        print(f"Gerçek: {true_label.upper()}")
        print(f"Tahmin: {pred_label.upper()} (Güven %{conf * 100:.1f})")

        # Görselleştir
        import matplotlib.pyplot as plt
        plt.imshow(sample_img.numpy().astype("uint8"))
        plt.title(f"Gerçek: {true_label} | Tahmin: {pred_label}")
        plt.axis("off")
        plt.show()
        break # Sadece 1 tane yapıp çıkar.

if __name__ == "__main__":
    main()