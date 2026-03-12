# 🧠 My Machine Learning Journey

A collection of Python-based AI and Machine Learning projects documenting my progress from fundamentals to intermediate-level applications. Each project is structured properly with clean code, organized folders, and real datasets.

---

## 📁 Projects Overview

### 1. 🚢 Titanic_ML_Project
> **Level:** Beginner → Intermediate | **Type:** Binary Classification

The classic Titanic survival prediction problem. This project covers the full ML pipeline from raw data to a trained model.

**What's covered:**
- Exploratory Data Analysis (EDA)
- Data cleaning & feature engineering
- Model training with scikit-learn (Logistic Regression, Random Forest, etc.)
- Model evaluation (accuracy, confusion matrix, ROC curve)

**Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

---

### 2. 🚗 Car_Price_Estimation_Project
> **Level:** Intermediate | **Type:** Regression

Predicting used car prices based on features like brand, mileage, year, and engine size.

**What's covered:**
- Data preprocessing & encoding categorical variables
- Regression modeling (Linear Regression, Ridge, etc.)
- Feature importance analysis
- Model performance evaluation (RMSE, R²)

**Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`

---

### 3. 👗 Fashion_MNIST_Project
> **Level:** Intermediate | **Type:** Image Classification (Deep Learning)

Classifying clothing items from the Fashion-MNIST dataset using neural networks.

**What's covered:**
- Working with image datasets
- Building neural networks with TensorFlow/Keras
- Training, validation, and test evaluation
- Visualizing predictions and loss/accuracy curves

**Libraries:** `tensorflow`, `keras`, `numpy`, `matplotlib`

---

### 4. 📰 BBC_News_Project
> **Level:** Intermediate | **Type:** Natural Language Processing (NLP)

Categorizing BBC news articles into topics (sport, politics, tech, entertainment, business).

**What's covered:**
- Text preprocessing (tokenization, stopword removal, TF-IDF)
- Text classification with ML models
- Evaluation with classification report
- Understanding NLP fundamentals

**Libraries:** `scikit-learn`, `nltk`, `pandas`, `numpy`

---

### 5. 🔁 Transfer_Learning_Project
> **Level:** Intermediate+ | **Type:** Deep Learning / Computer Vision

Applying transfer learning using pre-trained models (e.g. VGG16, ResNet) on a custom image dataset.

**What's covered:**
- Loading and fine-tuning pre-trained CNN models
- Freezing/unfreezing layers
- Custom dataset preparation
- Training with callbacks (EarlyStopping, ModelCheckpoint)

**Libraries:** `tensorflow`, `keras`, `numpy`, `matplotlib`

---

### 6. 🔥 PytorchBasics
> **Level:** Beginner → Intermediate | **Type:** Framework Fundamentals

Hands-on practice with PyTorch — tensors, autograd, building neural networks from scratch.

**What's covered:**
- Tensor operations and GPU support
- Autograd and backpropagation
- Building custom `nn.Module` models
- Training loops from scratch
- Comparison with high-level Keras API

**Libraries:** `torch`, `torchvision`, `numpy`, `matplotlib`

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Languages | Python 3.x |
| ML / Data | scikit-learn, pandas, numpy |
| Deep Learning | TensorFlow, Keras, PyTorch |
| NLP | NLTK, scikit-learn |
| Visualization | matplotlib, seaborn |
| Environment | virtualenv |

---

## 🚀 How to Run Any Project

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME

# 2. Create and activate a virtual environment
python -m venv myenv
# Windows:
myenv\Scripts\activate
# macOS/Linux:
source myenv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Navigate to a project folder and run
cd Titanic_ML_Project
python main.py
```

---

## 📈 My Learning Path

```
Titanic (Classic ML)  →  Car Price (Regression)  →  Fashion MNIST (Deep Learning)
        ↓
BBC News (NLP)  →  Transfer Learning (Advanced CV)  →  PyTorch Basics (Framework Deep Dive)
```

---

## 📌 Notes

- Each project folder contains its own scripts and (where applicable) dataset or download instructions.
- The `myenv/` virtual environment folder and system logs are excluded from this repository.

---

> 💡 *This repo is a living document of my ML learning journey — more projects will be added over time.*
