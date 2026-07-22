# 🧠 Decoding ADHD from EEG: A Hybrid Deep Learning Model for Diagnosis

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/)

## 📖 Overview

**Decoding ADHD from EEG** is a novel computational neuroscience and machine learning pipeline designed to identify early disruptions in temporal transitions between cognitive states associated with Attention-Deficit/Hyperactivity Disorder (ADHD) [cite: 1]. 

Individuals diagnosed with ADHD often experience ongoing patterns of inattention and impulsivity, and it is estimated that 25% of the U.S. population may be undiagnosed [cite: 1]. This project provides a theoretically-grounded, non-invasive biomarker framework that serves as a powerful supplement to clinical diagnosis [cite: 1]. 

The model constructs a theoretical "neural clock" by modeling the brain's structural connectome from electroencephalogram (EEG) data [cite: 1]. By extracting empirical eigenmodes and integrating them into the Wilson-Cowan neural field model, the pipeline simulates spatiotemporal patterns of excitation and inhibition [cite: 1]. A hybrid deep learning architecture then analyzes these fluctuating eigenmodes, achieving an outstanding **97% accuracy** in predicting ADHD across both adult and pediatric EEG datasets [cite: 1].

---

## ✨ Features

*   **Laplacian Eigenmode Graph Construction:** Converts raw EEG data into a structural connectome using Pearson correlation-weighted graphs and normalizes the Laplacian to extract spatial eigenmodes [cite: 1].
*   **Wilson-Cowan Neural Clock Simulations:** Evolves EEG signals using Wilson-Cowan differential equations to accurately model the balance between excitatory and inhibitory neuron populations over time [cite: 1].
*   **Hybrid Deep Learning Architecture:** 
    *   **1D Convolutional Neural Network (CNN):** Captures immediate, short-term bursts and patterns using a sliding window approach with ReLU activation [cite: 1].
    *   **Bidirectional Gated Recurrent Unit (GRU):** Captures long-term cognitive dependencies (e.g., memory and attention) by processing the latent temporal dependencies of the neural clock [cite: 1].
*   **Gaussian Temporal Smoothing:** Integrates a 1D Gaussian kernel convolution to act as a low-pass filter, reducing high-frequency noise and enhancing the model's ability to detect meaningful EEG patterns [cite: 1].
*   **Robust MLP Classification:** Utilizes a Multilayer Perceptron (MLP) with temporal mean pooling and dropout regularization for highly accurate binary classification (ADHD vs. Control) [cite: 1].

---

## 🛠️ Technologies Used

*   **Language:** Python 3.8+
*   **Graph/Network Processing:** `NetworkX` (for modeling the EEG connectome as a weighted graph) [cite: 1]
*   **Deep Learning Framework:** `PyTorch` or `TensorFlow` (for building the CNN, GRU, and MLP architectures)
*   **Numerical Computation:** `NumPy`, `SciPy` (for Laplacian eigendecomposition and numerical integration via Euler's method) [cite: 1]
*   **Data Processing:** `Pandas`, `Scikit-learn` (for Bayesian Optimization and cross-validation) [cite: 1]

---

## 🚀 Installation

Follow these steps to set up the project locally:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/eeg-adhd-neural-clocks.git
   cd eeg-adhd-neural-clocks
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scriptsctivate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 💻 Usage

To use the model to process EEG data and train the classifier, follow these steps:

### 1. Data Preparation
Place your raw EEG datasets (e.g., in `.mat` or `.edf` format) in the `data/raw/` directory. The pipeline supports both adult and pediatric EEG datasets [cite: 1].

### 2. Preprocessing & Eigenmode Extraction
Run the graph processing script to construct the Laplacian eigenmode graphs and generate the neural clock simulations [cite: 1]:
```bash
python scripts/simulate_neural_clocks.py --input data/raw/ --output data/processed/
```

### 3. Model Training
Train the hybrid CNN-GRU-MLP model using the preprocessed spatial-temporal data:
```bash
python main.py --mode train --data data/processed/ --epochs 200 --batch_size 64
```
*Note: The model utilizes a 5-second temporal window which is sufficient for reliable spectral estimates and capturing stable eigenmode transitions [cite: 1].*

### 4. Evaluation & Inference
Evaluate the model's performance on the test set:
```bash
python main.py --mode evaluate --model checkpoints/best_model.pth
```
This will output key metrics including Accuracy, Precision, Recall, F1, and F2 scores. (The optimized model achieves ~97% Accuracy and a ~96% F2 score) [cite: 1].

---

## 🤝 Contributing

Contributions make the open-source community an amazing place to learn, inspire, and create. Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---
*Disclaimer: This tool is intended for research purposes and to serve as a supplement to clinical diagnosis [cite: 1]. It should not replace professional medical advice.*
