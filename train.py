import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "bmw_cars_market_dataset_synthetic.csv")
MODEL_PATH = os.path.join(BASE_DIR, "bmw_price_model.pkl")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Target & Features (dropping target and car_id)
target = "price_usd"
X = df.drop(columns=[target, "car_id"], errors="ignore")
y = df[target]

# Identify feature types
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "string"]).columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

# Model & Pipeline
model = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42)
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model),
])

# Train-Test Split & Fit
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Evaluate
preds = pipeline.predict(X_test)
print("MAE:", round(mean_absolute_error(y_test, preds), 2))
print("R2 Score:", round(r2_score(y_test, preds), 4))

# Save compressed model
joblib.dump(pipeline, MODEL_PATH, compress=3)
print(f"Model saved successfully to {MODEL_PATH}")
