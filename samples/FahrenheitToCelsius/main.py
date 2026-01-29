import torch
import torch.nn as nn
import torch.optim as optim

print("pytorch version: ", torch.__version__)

# -----------------------------
# 1. Setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# 2. Training data
# -----------------------------
# Fahrenheit values
F = torch.tensor([-40, -10, 0, 8, 15, 22, 38], dtype=torch.float32).unsqueeze(1)

# Celsius values
C = (F - 32) * 5 / 9

# -----------------------------
# 3. Model definition
# -----------------------------
class TempNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = TempNet()

# -----------------------------
# 4. Loss and optimizer
# -----------------------------
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# -----------------------------
# 5. Training loop
# -----------------------------
epochs = 5000

for epoch in range(epochs):
    predictions = model(F)
    loss = criterion(predictions, C)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 400 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

# -----------------------------
# 6. Test the model
# -----------------------------
def predict(fahrenheit):
    with torch.no_grad():
        f_tensor = torch.tensor([[fahrenheit]], dtype=torch.float32)
        c_pred = model(f_tensor)
        return c_pred.item()

print("\nTesting:")
for f in [32, 68, 100]:
    print(f"{f}°F -> {predict(f):.2f}°C")

# -----------------------------
# 7. Show learned formula
# -----------------------------
weight = model.linear.weight.item()
bias = model.linear.bias.item()
print(f"\nLearned formula: C = {weight:.4f} * F + {bias:.4f}")
