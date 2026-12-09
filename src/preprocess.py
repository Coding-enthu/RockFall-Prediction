# src/preprocess.py
import numpy as np
import rasterio

def read_dem_tif(file_path):
    """Read DEM from GeoTIFF and return array and metadata"""
    with rasterio.open(file_path) as src:
        dem = src.read(1)
        meta = src.meta
    return dem, meta

def calculate_slope_aspect(dem):
    print("Calculating....")
    dzdx = np.gradient(dem, axis=1)
    dzdy = np.gradient(dem, axis=0)
    slope = np.sqrt(dzdx**2 + dzdy**2)
    aspect = np.arctan2(dzdy, dzdx)
    return slope, aspect

def calculate_curvature(dem):
    print("Calculating....")
    dzdx2 = np.gradient(np.gradient(dem, axis=1), axis=1)
    dzdy2 = np.gradient(np.gradient(dem, axis=0), axis=0)
    curvature = dzdx2 + dzdy2
    return curvature

def extract_dem_features(dem):
    print("Extracticting....")
    slope, aspect = calculate_slope_aspect(dem)
    curvature = calculate_curvature(dem)
    features = np.stack([dem.flatten(), slope.flatten(), aspect.flatten(), curvature.flatten()], axis=1)
    return features
