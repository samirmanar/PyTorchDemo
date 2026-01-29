import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

print("pytorch version: ", torch.__version__)

# -----------------------------
# 1. Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

batch_size = 64
learning_rate = 0.001
epochs = 5

# -----------------------------
# 2. Load Fashion-MNIST dataset
# -----------------------------
transform = transforms.Compose([
    transforms.ToTensor(),                  # Convert images to tensors
    transforms.Normalize((0.5,), (0.5,))    # Normalize to [-1, 1]
])

train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -----------------------------
# 3. Define the model
# -----------------------------
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # input 1x28x28 -> 32x28x28
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # 32x28x28 -> 64x28x28
        self.pool = nn.MaxPool2d(2, 2)                           # reduce size by 2 -> 64x14x14
        self.dropout = nn.Dropout(0.25)     # Randomly sets 25% of the neurons to zero during training to prevent overfitting
        
        # Fully connected layers
        self.fc1 = nn.Linear(64*14*14, 128) # After convolution + pooling, the image is flattened into a 1D vector: 64*14*14 = 12544 features.
        self.fc2 = nn.Linear(128, 10)       # 10 classes

        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))    # Conv1 + ReLU: detect basic patterns (edges)
        x = self.relu(self.conv2(x))    # Conv2 + ReLU: detect more complex features (textures, shapes)
        x = self.pool(x)                # Pooling: reduce size (28x28 → 14x14)
        x = self.dropout(x)             # Dropout: random regularization (prevent overfitting)
        x = x.view(x.size(0), -1)       # Flatten: convert 2D feature maps into a 1D vector
        x = self.relu(self.fc1(x))      # Fully connected + ReLU: combine features
        x = self.dropout(x)             # Dropout again: more regularization
        x = self.fc2(x)                 # Final FC layer: output 10 logits (one per class)
        return x

model = FashionCNN().to(device)

# -----------------------------
# 4. Loss and optimizer
# -----------------------------
criterion = nn.CrossEntropyLoss()  # For classification
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------------
# 5. Training loop
# -----------------------------
for epoch in range(epochs):
    model.train()
    running_loss = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")

# -----------------------------
# 6. Test the model
# -----------------------------
model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")

# -----------------------------
# 7. Make predictions on new samples
# -----------------------------
classes = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

data_iter = iter(test_loader)
images, labels = next(data_iter)
images, labels = images.to(device), labels.to(device)

outputs = model(images)
_, preds = torch.max(outputs, 1)

# Display first 5 predictions
plt.figure(figsize=(10,4))
for i in range(5):
    plt.subplot(1,5,i+1)
    plt.imshow(images[i].cpu().squeeze(), cmap='gray')
    plt.title(f"Pred: {classes[preds[i]]}\nTrue: {classes[labels[i]]}")
    plt.axis('off')
plt.show()
