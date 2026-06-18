import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Generate synthetic housing dataset
np.random.seed(42)
n_samples = 1000

data = {
    'size_sqft': np.random.randint(500, 5000, n_samples),
    'bedrooms': np.random.randint(1, 6, n_samples),
    'bathrooms': np.random.randint(1, 4, n_samples),
    'age_years': np.random.randint(1, 50, n_samples),
    'distance_cbd_km': np.random.uniform(1, 50, n_samples),
    'garage': np.random.randint(0, 2, n_samples),
}

df = pd.DataFrame(data)

# Generate realistic prices
df['price'] = (
    df['size_sqft'] * 150 +
    df['bedrooms'] * 10000 +
    df['bathrooms'] * 8000 -
    df['age_years'] * 500 -
    df['distance_cbd_km'] * 2000 +
    df['garage'] * 15000 +
    np.random.normal(0, 20000, n_samples)
)

# Features and target
X = df.drop('price', axis=1)
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# Evaluate
y_pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 40)
print("   HOUSE PRICE PREDICTOR RESULTS")
print("=" * 40)
print(f"R² Score:  {r2:.4f}")
print(f"RMSE:      ${np.sqrt(mse):,.2f}")
print()
print("Feature Coefficients:")
for feat, coef in zip(X.columns, model.coef_):
    print(f"  {feat:<20} {coef:>10.2f}")
print()

# Predict a sample house
sample = pd.DataFrame([{
    'size_sqft': 1800,
    'bedrooms': 3,
    'bathrooms': 2,
    'age_years': 10,
    'distance_cbd_km': 15,
    'garage': 1
}])
sample_scaled = scaler.transform(sample)
predicted_price = model.predict(sample_scaled)[0]
print(f"Sample Prediction:")
print(f"  3bed/2bath, 1800sqft, 10yrs old")
print(f"  Predicted Price: ${predicted_price:,.2f}")
