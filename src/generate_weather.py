# src/generate_weather.py
import numpy as np
import pandas as pd
import rasterio
from preprocess import calculate_slope_aspect

# Load DEM
dem_file = "data/dem.tif"
with rasterio.open(dem_file) as src:
    dem = src.read(1)

H, W = dem.shape
num_cells = H * W

# Synthetic rainfall (0-100 mm) and temperature (15-35 °C)
np.random.seed(42)
rainfall = np.random.uniform(0, 100, size=num_cells)
temperature = np.random.uniform(15, 35, size=num_cells)

# Generate mock risk labels
slope, _ = calculate_slope_aspect(dem)
slope_flat = slope.flatten()
risk_label = np.zeros(num_cells, dtype=int)

# Medium risk
risk_label[(slope_flat > np.percentile(slope_flat, 50)) & (rainfall > 40)] = 1
# High risk
risk_label[(slope_flat > np.percentile(slope_flat, 70)) & (rainfall > 70)] = 2

# Ensure at least one cell per class
risk_label[0] = 0   # Low
risk_label[1] = 1   # Medium
risk_label[2] = 2   # High

# Save to CSV
weather_df = pd.DataFrame({
    "rainfall": rainfall,
    "temperature": temperature,
    "risk_label": risk_label
})
weather_df.to_csv("data/weather.csv", index=False)
print("Synthetic weather data saved to data/weather.csv with all 3 classes.")
