import os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# ----------------------------
# Ayarlar
# ----------------------------
DEFAULT_MODEL_PATH = os.path.join("outputs", "models", "pizza_steak_final.keras")
DEFAULT_DATA_DIR = os.path.join("TRASFER_LEARNING_PROJECT", "pizza_steak")  # sende böyleyse kalsın


def get_class_names(data_dir: str):
    """
    Sınıf isimlerini klasörlerden çıkarır:
    data_dir/test/* altındaki klasör isimleri -> ['pizza', 'steak']
    Eğer bulunamazsa default döner.
    """
    test_dir = os.path.join(data_dir, "test")
    if os.path.isdir(test_dir):
        classes = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
        classes = sorted(classes)
        if classes:
            return classes
    return ["pizza", "steak"]


@st.cache_resource
def load_keras_model(model_path: str):
    """Modeli bir kez yükle, sayfa yenilense bile tekrar yüklemesin."""
    return tf.keras.models.load_model(model_path)


def preprocess_pil_image(img: Image.Image, target_size=(224, 224)):
    """
    Modelin içine preprocess katmanı koyduğun için burada sadece:
    - RGB
    - resize
    - float array
    - batch dimension
    yapıyoruz.
    """
    img = img.convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img).astype(np.float32)
    arr = np.expand_dims(arr, axis=0)  # (1, H, W, 3)
    return arr


def predict(model, img_arr, class_names):
    preds = model.predict(img_arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    return class_names[idx], float(preds[idx]), preds


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="Pizza vs Steak Classifier", page_icon="🍕", layout="centered")
st.title("🍕🥩 Pizza vs Steak — Görsel Sınıflandırma")
st.caption("Transfer Learning modelini kullanarak yüklediğin görselin pizza mı steak mi olduğunu tahmin eder.")

with st.sidebar:
    st.header("Ayarlar")

    model_path = st.text_input("Model yolu (.keras)", value=DEFAULT_MODEL_PATH)
    data_dir = st.text_input("Dataset kök dizini (class names için)", value=DEFAULT_DATA_DIR)

    image_size = st.selectbox("Görsel boyutu", options=[224, 192, 160], index=0)
    st.write("Not: Model 224 ile eğitildiyse 224 en iyisi.")

    st.divider()
    st.subheader("Model kontrol")
    st.write("Model dosyası var mı?")
    st.code(model_path)
    st.write("✅" if os.path.exists(model_path) else "❌ Model bulunamadı")

# Class names
class_names = get_class_names(data_dir)

# Model yükleme
if not os.path.exists(model_path):
    st.error("Model dosyası bulunamadı. Sidebar'dan doğru .keras yolunu gir.")
    st.stop()

try:
    model = load_keras_model(model_path)
except Exception as e:
    st.error(f"Model yüklenirken hata oluştu: {e}")
    st.stop()

st.success(f"Model yüklendi. Sınıflar: {class_names}")

uploaded = st.file_uploader("Bir görsel yükle (jpg/png)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img = Image.open(uploaded)
    st.image(img, caption="Yüklenen Görsel", use_container_width=True)

    img_arr = preprocess_pil_image(img, target_size=(image_size, image_size))

    with st.spinner("Tahmin yapılıyor..."):
        label, conf, raw = predict(model, img_arr, class_names)

    st.subheader("Tahmin Sonucu")
    st.write(f"**Tahmin:** `{label.upper()}`")
    st.write(f"**Güven:** `%{conf * 100:.1f}`")

    # Skorları göster
    st.subheader("Sınıf Skorları")
    for cls, score in zip(class_names, raw):
        st.write(f"- {cls}: %{float(score)*100:.2f}")

    st.divider()
    st.caption("İpucu: Modelin içinde preprocess/augmentation katmanları varsa inference'da otomatik doğru çalışır.")
else:
    st.info("Başlamak için bir görsel yükle.")
