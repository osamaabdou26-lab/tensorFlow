import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 1. Check device (GPU if available, else CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 2. Generate fake data: y = 2x + 1 + noise
torch.manual_seed(42)
X = torch.linspace(-10, 10, 100).unsqueeze(1)   # shape: (100, 1)
y = 2 * X + 1 + torch.randn(X.size()) * 2        # add some noise

X, y = X.to(device), y.to(device)

# 3. Define a simple model (1 input -> 1 output)
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)  # one linear layer

    def forward(self, x):
        return self.fc(x)

model = SimpleNet().to(device)

# 4. Loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 5. Training loop
epochs = 100
losses = []

for epoch in range(epochs):
    # Forward pass
    y_pred = model(X)
    loss = criterion(y_pred, y)

    # Backward pass + optimize
    optimizer.zero_grad()   # clear previous gradients
    loss.backward()         # compute gradients
    optimizer.step()        # update weights

    losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

# 6. Check learned parameters
w, b = model.fc.weight.item(), model.fc.bias.item()
print(f"\nLearned equation: y = {w:.3f}x + {b:.3f}")
print(f"Target equation:  y = 2.000x + 1.000")

# 7. Visualize results
model.eval()
with torch.no_grad():
    predictions = model(X).cpu()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Loss curve
axes[0].plot(losses)
axes[0].set_title('Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE Loss')
axes[0].grid(True, alpha=0.3)

# Predictions vs actual
axes[1].scatter(X.cpu(), y.cpu(), label='Data', alpha=0.6)
axes[1].plot(X.cpu(), predictions, color='red', label='Model prediction', linewidth=2)
axes[1].set_title('Model Fit')
axes[1].set_xlabel('X')
axes[1].set_ylabel('y')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()