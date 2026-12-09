# src/train_model.py
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocess import read_dem_tif, extract_dem_features

# Load DEM
dem, _ = read_dem_tif("data/dem.tif")
dem_features = extract_dem_features(dem)

# Load synthetic weather
weather_df = pd.read_csv("data/weather.csv")
dynamic_features = weather_df[['rainfall', 'temperature']].values
labels = weather_df['risk_label'].values

# Combine static + dynamic features
X = np.hstack([dem_features, dynamic_features])
y = labels

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train XGBoost
model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    objective='multi:softprob',
    use_label_encoder=False,
    eval_metric='mlogloss'
)
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "models/xgb_model.pkl")
print("Model trained and saved to models/xgb_model.pkl")

