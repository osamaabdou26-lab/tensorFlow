import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# 1. Check devices
print(f"TensorFlow version: {tf.__version__}")
print(f"GPUs available: {tf.config.list_physical_devices('GPU')}")

# 2. Generate fake data: y = 2x + 1 + noise
tf.random.set_seed(42)
np.random.seed(42)

X = np.linspace(-10, 10, 100).reshape(-1, 1).astype(np.float32)
y = (2 * X + 1 + np.random.randn(*X.shape) * 2).astype(np.float32)

# 3. Define a simple model (1 input -> 1 output)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1, input_shape=(1,))  # one linear layer
])

# 4. Compile: set loss function and optimizer
model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
    loss='mse'
)

model.summary()

# 5. Train the model
epochs = 100
history = model.fit(X, y, epochs=epochs, verbose=0)  # verbose=0 silences per-epoch output

# Print loss every 10 epochs
for epoch in range(9, epochs, 10):
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {history.history['loss'][epoch]:.4f}")

# 6. Check learned parameters
weights, bias = model.layers[0].get_weights()
print(f"\nLearned equation: y = {weights[0][0]:.3f}x + {bias[0]:.3f}")
print(f"Target equation:  y = 2.000x + 1.000")

# 7. Visualize results
predictions = model.predict(X, verbose=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Loss curve
axes[0].plot(history.history['loss'])
axes[0].set_title('Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE Loss')
axes[0].grid(True, alpha=0.3)

# Predictions vs actual
axes[1].scatter(X, y, label='Data', alpha=0.6)
axes[1].plot(X, predictions, color='red', label='Model prediction', linewidth=2)
axes[1].set_title('Model Fit')
axes[1].set_xlabel('X')
axes[1].set_ylabel('y')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
