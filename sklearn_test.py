import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Generate fake data: y = 2x + 1 + noise
np.random.seed(42)
X = np.linspace(-10, 10, 100).reshape(-1, 1)   # Scikit-learn expects 2D array for features
y = 2 * X.flatten() + 1 + np.random.randn(100) * 2

# 2. Initialize and train the model
model = LinearRegression()
model.fit(X, y)

# 3. Check learned parameters
w = model.coef_[0]
b = model.intercept_
print(f"Learned equation: y = {w:.3f}x + {b:.3f}")
print(f"Target equation:  y = 2.000x + 1.000")

# 4. Make predictions
y_pred = model.predict(X)
mse = mean_squared_error(y, y_pred)
print(f"Mean Squared Error: {mse:.4f}")

# 5. Visualize results
plt.figure(figsize=(8, 5))
plt.scatter(X, y, label='Data', alpha=0.6)
plt.plot(X, y_pred, color='red', label='Sklearn prediction', linewidth=2)
plt.title('Scikit-learn Linear Regression Fit')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
