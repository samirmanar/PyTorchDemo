# Fashion-MNIST Clothing Classification

## Overview
This project implements a Convolutional Neural Network (CNN) using PyTorch to classify clothing items from the Fashion-MNIST dataset. The model learns to recognize 10 different types of fashion items (T-shirts, trousers, shoes, etc.) with high accuracy.

## Project Description

### What is Fashion-MNIST?
Fashion-MNIST is a dataset containing 70,000 images of clothing and accessories. It serves as a more challenging alternative to the classic MNIST digit dataset. Each image is 28x28 pixels in grayscale and belongs to one of 10 classes:
- T-shirt/top, Trouser, Pullover, Dress, Coat
- Sandal, Shirt, Sneaker, Bag, Ankle boot

## Program Output

```bash
pytorch version:  2.10.0+cu130
Using device: cuda
Epoch 1/5, Loss: 0.4143
Epoch 2/5, Loss: 0.2613
Epoch 3/5, Loss: 0.2112
Epoch 4/5, Loss: 0.1770
Epoch 5/5, Loss: 0.1510
Test Accuracy: 92.12%
```

This high accuracy demonstrates that the CNN successfully learned to recognize the images.

![digits image](images.png)
