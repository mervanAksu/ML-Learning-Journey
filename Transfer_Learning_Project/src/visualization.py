import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.metrics import confusion_matrix

class Visualizer:
    def __init__(self, out_dir = "outputs/figures"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def plot_history(self, history, name="training"):
        # history = self.model.fit(...)
        hist = history.history

        # Loss
        plt.figure()
        plt.plot(hist.get("loss", []))
        plt.plot(hist.get("val_loss", []))
        plt.title(f"{name} - Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend(["train", "val"])
        plt.savefig(self.out_dir / f"{name}_loss.png", dpi = 150, bbox_inches="tight")
        plt.close()

        # Accuracy
        plt.figure()
        plt.plot(hist.get("accuracy", []))
        plt.plot(hist.get("val_accuracy", []))
        plt.title(f"{name} - Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend(["train", "val"])
        plt.savefig(self.out_dir / f"{name}_acc.png", dpi=150, bbox_inches="tight")
        plt.close()

    def plot_confusion_matrix(self, y_true, y_pred, class_names, name="test"):
        cm = confusion_matrix(y_true, y_pred)

        plt.figure()
        plt.imshow(cm)
        plt.title(f"{name} - Confusion Matrix")
        plt.xticks(np.arange(len(class_names)), class_names, rotation=30, ha="right")
        plt.yticks(np.arange(len(class_names)), class_names)
        plt.xlabel("Predicted")
        plt.ylabel("True")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                plt.text(j, i, str(cm[i, j]), ha="center", va="center")

        plt.savefig(self.out_dir / f"{name}_cm.png", dpi=150, bbox_inches="tight")
        plt.close()
        