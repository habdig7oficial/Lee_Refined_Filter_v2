import h5py
import numpy as np
import rasterio
from rasterio.transform import from_origin

# 1. Open the HDF5 file and read the dataset
file_path = "../../inputs/swiss_alps.h5"
dataset_path = 'science/LSAR/RIFG/swaths/frequencyA/interferogram/HH/wrappedInterferogram'

with h5py.File(file_path, 'r') as f:
    # Load dataset into a NumPy array
    data = f[dataset_path][()].astype(np.float32)
    
    # Optional: If your .h5 file stores geotransform attributes directly, extract them here.
    # Otherwise, define them manually based on your dataset specifications.

height, width = data.shape

# 2. Define geospatial reference parameters 
# Example: Top-left corner coordinates (longitude, latitude), pixel size, and CRS (e.g., WGS84 / EPSG:4326)
west, north = -46.6333, -23.5500  # Top-left coordinates
x_res, y_res = 0.0001, 0.0001     # Pixel width and height in map units

# Create an affine transformation matrix
transform = from_origin(west, north, x_res, y_res)

# Define Coordinate Reference System (CRS) - e.g., WGS84 geographic or a local UTM zone
crs = rasterio.crs.CRS.from_epsg(4326) 

# 3. Write the array to a GeoTIFF file
output_geotiff = 'output_sar_image.tif'

meta = {
    'driver': 'GTiff',
    'height': height,
    'width': width,
    'count': 1,                  # Number of bands (1 for single 2D array)
    'dtype': data.dtype,
    'crs': crs,
    'transform': transform,
    'compress': 'lzw'            # Optional compression to reduce file size
}

with rasterio.open(output_geotiff, 'w', **meta) as dst:
    dst.write(data, 1)  # Write data to band 1

print(f"GeoTIFF successfully saved to: {output_geotiff}")