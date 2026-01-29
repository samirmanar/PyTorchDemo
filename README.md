
# PyTorch Demo
A collection of PyTorch learning samples demonstrating fundamental machine learning concepts with practical examples.

## Overview
This repository contains hands-on examples of using PyTorch for various machine learning tasks, from simple regression to image classification. Perfect for those getting started with deep learning and neural networks.

## Samples Included
- **Digits MNIST** - CNN-based classifier for handwritten digit recognition
- **Fashion MNIST** - CNN model for fashion item classification
- **Fahrenheit to Celsius** - Simple linear regression to learn temperature conversion

### Quick Start
1. Create and activate Python environment:

```bash
python -m venv .venv
.venv\Scripts\activate
python.exe -m pip install --upgrade pip
```

2. Install dependencies:
```bash
pip install matplotlib torch torchvision --index-url https://download.pytorch.org/whl/cu130
```
3. Run any sample:
```bash
python samples/DigitsMNIST/main.py
```

Note: The demo samples are located under the *samples* folder.

### Features
- GPU/CUDA support detection and utilization
- Complete training pipelines with data loading and - evaluation
- Visualization of results with Matplotlib
- Well-commented code for learning purposes
