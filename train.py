import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
df = pd.read_csv(BASE_DIR / "sleep_mobile_stress_dataset_15000.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Select features
features = [
    "stress_level",
    "phone_usage_before_sleep_minutes",
    "daily_screen_time_hours",
    "sleep_duration_hours",
    "notifications_received_per_day",
    "physical_activity_minutes"
]

target = "sleep_quality_score"

# Check required columns
required = features + [target]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Input and output
X = df[features]
y = df[target]

# Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), features)
])

# Create ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=50,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    ))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
print("Training model...")
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("MAE:", round(mean_absolute_error(y_test, predictions), 4))
print("R2 Score:", round(r2_score(y_test, predictions), 4))

# Train using complete dataset
model.fit(X, y)

# Save model
joblib.dump(model, BASE_DIR / "model.joblib")

print("Model saved successfully!")