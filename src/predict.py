# # src/predict.py
# import numpy as np
# import pandas as pd
# import joblib
# import rasterio
# import matplotlib.pyplot as plt
# from matplotlib.colors import ListedColormap
# from scipy.ndimage import binary_dilation
# from preprocess import read_dem_tif, extract_dem_features

# # -------------------------
# # Toggles
# # -------------------------
# SMOOTH_RISK_MAP = False  # Apply dilation to risky areas
# USE_RGB_COLORS = True   # Use custom RGB colors

# # -------------------------
# # 1️⃣ Load DEM and extract features
# # -------------------------
# dem, _ = read_dem_tif("data/dem.tif")
# dem_features = extract_dem_features(dem)

# # -------------------------
# # 2️⃣ Load weather data
# # -------------------------
# weather_df = pd.read_csv("data/weather.csv")
# dynamic_features = weather_df[['rainfall', 'temperature']].values

# # -------------------------
# # 3️⃣ Combine features
# # -------------------------
# X = np.hstack([dem_features, dynamic_features])

# # -------------------------
# # 4️⃣ Load trained model
# # -------------------------
# model = joblib.load("models/xgb_model.pkl")

# # -------------------------
# # 5️⃣ Predict risk labels
# # -------------------------
# probs = model.predict_proba(X)
# risk_scores = np.argmax(probs, axis=1).reshape(dem.shape)  # 0,1,2 discrete

# # -------------------------
# # 6️⃣ Optional smoothing/dilation
# # -------------------------
# risk_map = risk_scores.copy()
# if SMOOTH_RISK_MAP:
#     # Expand high-risk areas
#     high_risk = (risk_map == 2)
#     high_risk_dilated = binary_dilation(high_risk, iterations=1)
#     risk_map[high_risk_dilated] = 2

#     # Expand medium-risk areas without overwriting high-risk
#     medium_risk = (risk_map == 1)
#     medium_risk_dilated = binary_dilation(medium_risk, iterations=1)
#     risk_map[medium_risk_dilated & (risk_map != 2)] = 1

# # -------------------------
# # 7️⃣ Plot and save PNG overlay
# # -------------------------
# plt.figure(figsize=(10,8))
# plt.imshow(dem, cmap='gray', alpha=0.7)  # base DEM

# if USE_RGB_COLORS:
#     # Custom RGB colormap: Low=Red, Medium=Green, High=Yellow
#     cmap = ListedColormap(['green', 'yellow', 'red'])
#     plt.imshow(risk_map, cmap=cmap, alpha=0.4)
# else:
#     plt.imshow(risk_map, cmap='jet', alpha=0.4)

# plt.colorbar(label='Risk Level')
# plt.title("Rockfall Risk Map Overlay")
# plt.axis('off')

# # Save PNG
# plt.savefig("outputs/risk_map.png", bbox_inches='tight', dpi=300)
# plt.show()

# print("Risk map saved as outputs/risk_map.png")
# if SMOOTH_RISK_MAP:
#     print("Smoothing/dilation applied to risky areas.")
# else:
#     print("Raw risk map without smoothing/dilation.")



# src/predict.py
import numpy as np
import pandas as pd
import joblib
import rasterio
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.ndimage import maximum_filter
from preprocess import read_dem_tif, extract_dem_features

# -------------------------
# Toggles
# -------------------------
SMOOTH_RISK_MAP = False       # Apply smoothing/expansion
USE_RGB_COLORS = True        # Use red/green/yellow colors
SMOOTH_METHOD = 'max_filter' # 'max_filter' or 'dilation'

# -------------------------
# 1️⃣ Load DEM and extract features
# -------------------------
dem, _ = read_dem_tif("data/dem.tif")
dem_features = extract_dem_features(dem)

# -------------------------
# 2️⃣ Load weather data
# -------------------------
weather_df = pd.read_csv("data/weather.csv")
dynamic_features = weather_df[['rainfall', 'temperature']].values

# -------------------------
# 3️⃣ Combine features
# -------------------------
X = np.hstack([dem_features, dynamic_features])

# -------------------------
# 4️⃣ Load trained model
# -------------------------
model = joblib.load("models/xgb_model.pkl")

# -------------------------
# 5️⃣ Predict risk labels
# -------------------------
probs = model.predict_proba(X)
risk_scores = np.argmax(probs, axis=1).reshape(dem.shape)  # 0,1,2 discrete

# -------------------------
# 6️⃣ Optional smoothing / expansion
# -------------------------
risk_map = risk_scores.copy()

if SMOOTH_RISK_MAP:
    if SMOOTH_METHOD == 'max_filter':
        # Use maximum filter to expand higher risk zones
        risk_map = maximum_filter(risk_map, size=2)  # 3x3 neighborhood
    elif SMOOTH_METHOD == 'dilation':
        # Previous dilation method
        from scipy.ndimage import binary_dilation
        # Expand high-risk
        high_risk = (risk_map == 2)
        high_risk_dilated = binary_dilation(high_risk, iterations=1)
        risk_map[high_risk_dilated] = 2
        # Expand medium-risk
        medium_risk = (risk_map == 1)
        medium_risk_dilated = binary_dilation(medium_risk, iterations=1)
        risk_map[medium_risk_dilated & (risk_map != 2)] = 1

# -------------------------
# 7️⃣ Plot and save PNG overlay
# -------------------------
plt.figure(figsize=(10,8))
plt.imshow(dem, cmap='gray', alpha=0.7)  # base DEM

if USE_RGB_COLORS:
    cmap = ListedColormap(['green', 'yellow', 'red'])
    plt.imshow(risk_map, cmap=cmap, alpha=0.5)
else:
    plt.imshow(risk_map, cmap='jet', alpha=0.5)

plt.colorbar(label='Risk Level')
plt.title("Rockfall Risk Map Overlay (Smoothed High-Risk Areas)")
plt.axis('off')

plt.savefig("outputs/risk_map.png", bbox_inches='tight', dpi=300)
plt.show()

print("Risk map saved as outputs/risk_map.png with smoothing:", SMOOTH_RISK_MAP)
