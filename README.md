Semiconductor Wafer Defect Detection Using Deep Learning

An end-to-end computer vision project for automated semiconductor wafer map defect classification using Convolutional Neural Networks (CNNs) and the WM-811K dataset.

Developed by: Anshu Mittal
Domain: Artificial Intelligence | Deep Learning | Computer Vision
Framework: TensorFlow / Keras
Deployment: Streamlit

⸻

1. Project Overview

Semiconductor manufacturing requires reliable inspection methods to identify defect patterns on silicon wafers. These patterns can provide useful information about manufacturing inconsistencies and production quality.

This project develops a deep learning-based system that classifies semiconductor wafer maps into nine defect categories.

The system includes:

* Dataset preprocessing and preparation.
* Wafer map image classification.
* CNN-based model training.
* Model evaluation using classification metrics.
* Interactive prediction through a Streamlit application.

2. Project Objectives

* Develop an automated wafer defect classification pipeline.
* Apply deep learning techniques to semiconductor inspection.
* Evaluate classification performance across multiple defect categories.
* Explore the challenges of class imbalance in wafer map datasets.
* Deploy the trained model through an interactive web application.

3. Dataset

Dataset: WM-811K Wafer Map Dataset

The project uses wafer map samples representing different spatial defect patterns.

Classification Categories

1. Center
2. Donut
3. Edge-Loc
4. Edge-Ring
5. Loc
6. Near-full
7. Random
8. Scratch
9. None

Unlabelled samples are excluded from supervised classification.

4. Methodology

The project follows an end-to-end machine learning workflow.

Stage 1: Data Preparation

* Load and inspect wafer map data.
* Extract defect labels.
* Filter unlabelled samples.
* Prepare input data for model training.

Stage 2: Preprocessing

* Standardize wafer map dimensions.
* Normalize input representations.
* Prepare training, validation and test datasets.

Stage 3: Model Development

* Build a Convolutional Neural Network using TensorFlow/Keras.
* Train the network for nine-class classification.
* Apply regularization techniques.

Stage 4: Model Evaluation

Evaluate the model using:

* Accuracy
* Balanced Accuracy
* Test Loss
* Precision
* Recall
* F1-score
* Confusion Matrix

Stage 5: Deployment

Integrate the trained model into a Streamlit application for interactive wafer defect predictions.

5. Model Performance

The reported results on the held-out test split are:

Evaluation Metric	Result
Test Accuracy	89.37%
Balanced Accuracy	89.30%
Test Loss	0.309

These are the results reported by the current project evaluation. Further independent validation and architecture comparisons can be conducted as future research.

6. Project Visualizations

1. Defect Distribution

2. Training Performance

3. Confusion Matrix

4. Project Architecture

7. Technology Stack

Area	Technologies
Programming	Python
Deep Learning	TensorFlow, Keras
Computer Vision	OpenCV, Pillow
Numerical Computing	NumPy
Data Analysis	Pandas, Scikit-learn
Visualization	Matplotlib, Seaborn
Deployment	Streamlit
Version Control	Git, GitHub

8. Repository Structure

Semiconductor-Wafer-Defect-Detection/
│
├── documentation/
│   └── Semiconductor Wafer Defect Detection Project Report Anshu Mittal.pdf
│
├── models/
│   ├── semiconductor_wafer_final.keras
│   └── class_names.npy
│
├── results/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── defect_distribution.png
│   ├── project_architecture.jpeg
│   ├── project_results.csv
│   └── training_performance.png
│
├── streamline_app.py
├── semiconductor-wafer-defect-detection.ipynb
├── requirements.txt
├── LICENSE
└── README.md

9. Installation and Usage

Clone the Repository

git clone https://github.com/anshumittal-hub/Semiconductor-Wafer-Defect-Detection.git

Navigate to the Project

cd Semiconductor-Wafer-Defect-Detection

Install Dependencies

pip install -r requirements.txt

Run the Application

streamlit run streamline_app.py

10. Live Demonstration

The project includes an interactive Streamlit application for wafer map prediction.

Open the Streamlit Application

11. Current Limitations

* Performance depends on the quality and distribution of the training data.
* Minority defect categories require careful evaluation.
* Results on WM-811K do not automatically establish generalization to other semiconductor manufacturing datasets.
* Additional explainability and cross-dataset validation studies would strengthen the research.

12. Future Research Directions

Potential extensions include:

* Comparative evaluation of CNN architectures.
* Class imbalance handling and ablation studies.
* Grad-CAM-based model explainability.
* Model confidence calibration.
* Inference speed and computational efficiency analysis.
* Evaluation on additional wafer map datasets.

13. Research Relevance

This project explores the intersection of deep learning, computer vision and semiconductor manufacturing.

It provides a practical foundation for investigating automated visual inspection and intelligent defect classification systems.

14. Author

Anshu Mittal
B.Tech Computer Science and Engineering (Artificial Intelligence)

GitHub: anshumittal-hub

⸻

This repository is an academic and portfolio project. Reported performance metrics reflect the current project’s evaluation and should not be interpreted as a guarantee of performance in industrial manufacturing environments.
