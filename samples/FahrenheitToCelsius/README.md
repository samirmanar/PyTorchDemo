
# Fahrenheit to Celsius Neural Network

## Overview
This program demonstrates a simple neural network using PyTorch to learn the mathematical relationship between Fahrenheit and Celsius temperatures.

## Program Description
The program:
1. Creates a simple linear neural network with one input and one output
2. Trains the model on known Fahrenheit-to-Celsius conversion pairs using Mean Squared Error (MSE) loss
3. Tests the trained model on unseen temperature values
4. Displays the learned linear formula that approximates the conversion equation

## Program Output

```bash
pytorch version:  2.10.0+cu130
Using device: cuda
Epoch 0, Loss: 1111.238892
Epoch 400, Loss: 159.838409
Epoch 800, Loss: 86.068680
Epoch 1200, Loss: 42.114693
Epoch 1600, Loss: 18.021679
Epoch 2000, Loss: 6.453758
Epoch 2400, Loss: 1.833116
Epoch 2800, Loss: 0.387479
Epoch 3200, Loss: 0.056593
Epoch 3600, Loss: 0.005232
Epoch 4000, Loss: 0.000275
Epoch 4400, Loss: 0.000007
Epoch 4800, Loss: 0.000000

Testing:
32°F -> 0.00°C
68°F -> 20.00°C
100°F -> 37.78°C

Learned formula: C = 0.5556 * F + -17.7776
```
