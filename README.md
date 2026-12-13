# 🔬 Semiconductor Wafer Defect Detection

A deep learning–based computer vision system for automated multi-class semiconductor wafer map defect classification using Convolutional Neural Networks (CNNs) trained on the **WM-811K** dataset.

## 🚀 Live Demo

[Open Semiconductor Wafer Defect Detection App](https://semiconductor-wafer-defect-detection-kswxvrzdeupm7dzdg2tba2.streamlit.app)
---

## 🎯 Project Objective

Semiconductor fabrication relies on early, accurate identification of spatial defect patterns on silicon wafers to diagnose manufacturing anomalies and improve yield. This project explores an end-to-end deep learning pipeline—from raw wafer map preprocessing and class-imbalance mitigation to interactive model deployment—to automate defect classification across nine distinct wafer pattern categories.

---

## 📊 Model Performance

The CNN model was evaluated on a held-out test split of the WM-811K semiconductor wafer dataset:

| Evaluation Metric | Result |
| :--- | :--- |
| **Test Accuracy** | **89.37%** |
| **Balanced Accuracy** | **89.30%** |
| **Test Loss** | **0.309** |

> **Key Technical Highlight:** Because the WM-811K dataset exhibits severe class imbalance across defect types, we addressed class skew during training using **class weighting and data augmentation** and tracked **Balanced Accuracy (89.30%)** alongside overall accuracy to ensure strong minority-class generalization.

---

## 📈 Project Visualizations

### 1. Defect Distribution
![Defect Distribution](results/defect_distribution.png)

### 2. Training Performance
![Training Performance](results/training_performance.png)

### 3. Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

---

## 🏗 Project Architecture

![Project Architecture](results/project_architecture.jpeg)

---

## 🔬 Methodology

1. **Dataset Acquisition:** Utilized the real-world **WM-811K** wafer map dataset containing labeled semiconductor wafer dies.
2. **Data Preprocessing:** Filtered out unlabeled wafer maps, standardized spatial dimensions, normalized pixel/die states, and partitioned data into training, validation, and test splits.
3. **Multi-Class Classification:** Trained the model to distinguish across **9 defect categories** (*Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, and None*).
4. **Model Development:** Designed and trained a custom Convolutional Neural Network (CNN) in TensorFlow/Keras with regularization to prevent overfitting.
5. **Evaluation & Error Analysis:** Assessed generalization using Test Accuracy, Balanced Accuracy, categorical cross-entropy loss, per-class precision/recall (`results/classification_report.txt`), and a confusion matrix.
6. **Deployment:** Deployed the trained `.keras` model into an interactive **Streamlit** web application for real-time wafer map inference.

---

## 🛠 Technologies Used

* **Languages & Core Libraries:** Python, NumPy
* **Deep Learning:** TensorFlow, Keras (Convolutional Neural Networks)
* **Image Processing:** OpenCV, Pillow (PIL)
* **Deployment & Visualization:** Streamlit, Matplotlib / Seaborn

---

## 📁 Project Structure

```text
Semiconductor-Wafer-Defect-Detection/
├── documentation/
│   └── Semiconductor Wafer Defect Detection Project Report Anshu Mittal.pdf
├── models/
│   ├── semiconductor_wafer_final.keras
│   └── class_names.npy
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── defect_distribution.png
│   ├── project_architecture.jpeg
│   ├── project_results.csv
│   └── training_performance.png
├── streamline_app.py
├── semiconductor-wafer-defect-detection.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 💻 Local Installation & Reproducibility

To run the Streamlit inference dashboard locally:

```bash
# 1. Clone the repository
git clone https://github.com
cd Semiconductor-Wafer-Defect-Detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run streamline_app.py
```

---

## 📄 Project Documentation

For a comprehensive breakdown of the dataset analysis, architecture choices, experimental results, limitations, and future work, view the full technical report:

**[Download Project Report (PDF)](documentation/Semiconductor%20Wafer%20Defect%20Detection%20Project%20Report%20Anshu%20Mittal.pdf)**
