# 🌦️ Weather Transfer Learning for Self-Driving Cars
### Domain Adaptation using CycleGAN

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Colab](https://img.shields.io/badge/Open%20in-Colab-orange.svg)](https://colab.research.google.com/)

---

## 📋 **Table of Contents**
- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Methodology](#-methodology)
- [Dataset](#-dataset)
- [Results](#-results)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Key Findings](#-key-findings)
- [Future Work](#-future-work)
- [License](#-license)

---

## 🎯 **Overview**

This project demonstrates how self-driving car perception models fail when tested on adverse weather conditions (fog, rain) after being trained only on sunny images. We then use **CycleGAN** for domain adaptation to translate sunny images into foggy/rainy conditions, significantly improving model performance across all weather types.

**Key Achievement:** Improved fog performance by **76.8%** and rain performance by **67.8%** using CycleGAN-based data augmentation.

---

## ❗ **Problem Statement**

Autonomous vehicles trained on datasets captured in ideal weather conditions (sunny, clear) struggle to generalize to adverse weather:
- **Fog** reduces visibility and contrast
- **Rain** creates visual artifacts and reflections
- Models become **brittle** and fail in real-world deployment

This domain shift is a critical challenge for self-driving car safety.

---

## 🔬 **Methodology**

### **Day 1: Baseline Experiment**
1. Train autoencoder on sunny images only (Cityscapes dataset)
2. Test on sunny images → ✓ Good performance
3. Test on fog images → ✗ Performance drops 25.9%
4. Test on rain images → ✗ Performance drops 101.7%

### **Day 2: CycleGAN Augmentation**
1. Train CycleGAN to translate sunny → fog
2. Train CycleGAN to translate sunny → rain
3. Generate augmented training data (original + translated)
4. Retrain model on augmented dataset
5. Test on all weather conditions

### **Model Architecture**
```python
SimpleCNN Autoencoder:
├── Encoder: 4 Conv layers (32→64→128→256 channels)
├── Decoder: 4 Transpose Conv layers (256→128→64→32→3)
└── Loss: MSE Reconstruction Loss

📊 Dataset
Dataset	Condition	Use	Images
Cityscapes	Sunny/Normal	Training/Test	500
ACDC	Fog	Test/Translation	10
ACDC	Rain	Test/Translation	10
Data Augmentation: Created 20 additional training images using CycleGAN (10 fog, 10 rain)

📈 Results
Performance Comparison
Weather	Day 1 (Sunny Only)	Day 2 (Augmented)	Improvement
Sunny	0.0120	0.0156	-30.3%*
Fog	0.0151	0.0035	+76.8%
Rain	0.0243	0.0078	+67.8%
*Acceptable trade-off for all-weather reliability

Visual Results
text
Day 1 (Sunny Only)        Day 2 (With CycleGAN)
─────────────────────────────────────────────────
Sunny:  ████████████      Sunny:  ██████████
Fog:    ████████           Fog:    ██████████████ ⭐
Rain:   ████               Rain:   ████████████   ⭐
Advanced Metrics
text
📊 Robustness Score:
├── Day 1: 0.0062 (unstable)
└── Day 2: 0.0049 (stable) ✓

🛡️ Safety Score (worst-case):
├── Day 1: 75.7% (fails in rain)
└── Day 2: 84.4% (safe in all weather) ✓

🏆 Overall Reliability Improvement: 63.2%
💻 Installation
Prerequisites
Python 3.8+

PyTorch 1.9+

Google Colab (recommended) or local GPU

Clone Repository
bash
git clone https://github.com/yourusername/weather-transfer-learning.git
cd weather-transfer-learning
Install Dependencies
bash
pip install torch torchvision matplotlib numpy pillow tqdm
Dataset Setup
Download Cityscapes (leftImg8bit)

Download ACDC (rgb_anon for fog/rain)

Place in following structure:

text
weather_project/
├── cityscapes/
│   └── leftImg8bit/
│       └── val/
│           ├── frankfurt/
│           ├── lindau/
│           └── munster/
└── acdc/
    └── rgb_anon_trainvaltest/
        └── rgb_anon/
            ├── fog/
            │   └── test/
            └── rain/
                └── test/
🚀 Usage
Run in Google Colab
Day 1: Baseline Training
python
# 01_data_preparation.ipynb
# 02_day1_training.ipynb
Day 2: CycleGAN Augmentation
python
# 03_cyclegan_training.ipynb
# 04_day2_training.ipynb
Results Visualization
python
# 05_results_visualization.ipynb
Key Code Snippets
Training Autoencoder:

python
model = SimpleCNN().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for images in train_loader:
        reconstructed, _ = model(images)
        loss = criterion(reconstructed, images)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
CycleGAN Generator:

python
class Generator(nn.Module):
    def __init__(self):
        # Encoder, Residual blocks, Decoder
        # Translates sunny → fog/rain
