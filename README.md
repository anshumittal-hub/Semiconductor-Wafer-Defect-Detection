# Semiconductor Wafer Defect Detection

## 🚀 Live Demo

[Open Semiconductor Wafer Defect Detection App](https://semiconductor-wafer-defect-detection-kswxvrzdeupm7dzdg2tba2.streamlit.app)

Check out the live application here:

Semiconductor Wafer Defect Detection Dashboard

A CNN-based deep learning application for semiconductor wafer defect classification using the WM-811K dataset.
---

## 📊 Model Performance

The CNN model was evaluated on the WM-811K semiconductor wafer dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 89.37% |
| Balanced Accuracy | 89.30% |
| Test Loss | 0.309 |

## 📈 Project Visualizations

### 1. Defect Distribution
![Defect Distribution](defect_distribution.png)

### 2. Training Performance
![Training Performance](training_performance.png)

### 3. Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Streamlit
- Convolutional Neural Networks (CNN)
🔬 Methodology

The project follows a deep learning-based workflow for semiconductor wafer defect classification.

1. Dataset: Used the WM-811K wafer map dataset.
2. Data Preprocessing: Cleaned the dataset, removed unlabelled samples and prepared wafer maps for model training.
3. Class Classification: Worked with nine defect categories.
4. Model Development: Developed a Convolutional Neural Network (CNN) using TensorFlow and Keras.
5. Model Evaluation: Evaluated performance using accuracy, balanced accuracy, loss and a confusion matrix.
6. Deployment: Integrated the trained model into an interactive Streamlit dashboard for wafer map predictions.

🎯 Project Objective

To explore how deep learning and computer vision can support automated semiconductor wafer defect classification.
## 🏗️ Project Architecture

![Project Architecture](project_architecture.jpeg)
📁 Project Structure

semiconductor-wafer-defect-detection/
│
├── models/
│   ├── semiconductor_wafer_final.keras
│   └── class_names.npy
│
├── app.py
├── streamline_app.py
├── requirements.txt
├── semiconductor-wafer-defect-detection.ipynb
├── classification_report.txt
├── confusion_matrix.png
├── defect_distribution.png
├── training_performance.png
├── project_results.csv
├── project_architecture.jpeg
└── README.md
## 📄 Project Documentation

For a detailed explanation of the project, dataset, methodology, model evaluation, results, limitations, and future work, see the full project report:

[Download Project Report (PDF)](Documentation/Semiconductor_Wafer_Defect_Detection_Project_Report_Anshu_Mittal.pdf)
