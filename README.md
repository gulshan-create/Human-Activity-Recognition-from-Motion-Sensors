#                                      Human Activity Recognition from Motion Sensors

                                  Machine Learning | Linear SVM vs Multilayer Perceptron (MLP)

##  Project Overview

This project focuses on **Human Activity Recognition (HAR)** using motion-sensor data from the HHAR (Heterogeneity Human Activity Recognition) dataset.

The objective is to classify six human activities using accelerometer and gyroscope-based FFT features and compare two machine learning approaches:

- **Linear Support Vector Machine (SVM)**
- **Multilayer Perceptron (MLP)** using PyTorch

## Activities Classified

The models classify the following six activities:

1. Bike
2. Sit
3. Stand
4. Walk
5. Stairsup
6. Stairsdown

##  Project Workflow

1. **Data Preprocessing:** Load training, validation and testing datasets.
2. **Feature Extraction:** Extract Mean, Standard Deviation, Minimum and Maximum from 120 FFT coordinates, resulting in 480 features per sample.
3. **Feature Scaling:** Apply StandardScaler, fitted only on training data.
4. **Model Development:** Implement Linear SVM and a two-hidden-layer MLP.
5. **Model Training:** Train models and select configurations using validation performance.
6. **Evaluation:** Compare models using Accuracy, Precision, Recall, Macro-F1 and Confusion Matrix.

##  MLP Architecture

| Layer | Configuration |
|---|---|
| Input | 480 features |
| Hidden Layer 1 | 128 neurons + ReLU |
| Dropout 1 | 25% |
| Hidden Layer 2 | 64 neurons + ReLU |
| Dropout 2 | 20% |
| Output | 6 classes |

**Training configuration:**
- Optimizer: Adam
- Loss: Weighted Cross-Entropy Loss
- Learning Rate: 0.001
- Maximum Epochs: 20
- Batch Size: 2048
- Early Stopping Patience: 4

## Results

Performance on the held-out test dataset:

| Metric   | Linear SVM| MLP |
| Accuracy | 71.75% | **86.50%** |
| Macro-F1 | 59.98% | **72.34%** |
| Model Size | 0.0339 MB | 0.2811 MB |

The MLP achieved better test accuracy and Macro-F1, while Linear SVM had a smaller model size.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyTorch
- Jupyter Notebook

## Repository Contents

- Jupyter Notebook – Implementation and experiments
- `ELL7286_REPORT.pdf` – Project report
- CSV files – Class distribution, training history and evaluation results
- PNG files – Confusion matrices, learning curves and class distribution
- Model files – Trained SVM and MLP models

##  Academic Context

**Course:** ELL7286 – Introduction to Machine Learning  
**Project:** Final Coding Assignment

This project was developed as part of the course assignment and is shared for educational and portfolio purposes.

## ⚠️ Limitations

The test partition represents a held-out user. The results therefore provide an evaluation on that user, rather than a guarantee of performance across all unseen users. Further testing with multiple held-out users would be useful.

## 🙏 Acknowledgement

I acknowledge the HHAR dataset and the open-source Python libraries used in this project, including NumPy, Pandas, Matplotlib, Scikit-learn and PyTorch. AI assistance was used during development and learning.

---

**If you find this project useful, feel free to explore the notebook and results.**
