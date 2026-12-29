import numpy as np

def _normalize_lon(lon):
    """Normalize longitude to [-pi, pi]"""
    return (lon + np.pi) % (2 * np.pi) - np.pi

def prepare_polygon_ray(polygon):
    """
    polygon: array-like of shape (N, 2) in degrees [(lat, lon), ...]
    
    Returns precomputed structure for fast queries.
    """
    poly = np.asarray(polygon, dtype=np.float64)

    lat = np.radians(poly[:, 0])
    lon = _normalize_lon(np.radians(poly[:, 1]))

    lat_next = np.roll(lat, -1)
    lon_next = np.roll(lon, -1)

    # Bounding box (cheap early rejection)
    bbox = (
        lat.min(), lat.max(),
        lon.min(), lon.max()
    )

    return lat, lon, lat_next, lon_next, bbox

def point_in_polygon_ray(point, prep):
    """
    point: (lat, lon) in degrees
    prep: output of prepare_polygon
    
    Returns: True if inside, False otherwise
    """
    lat_arr, lon_arr, lat_next, lon_next, bbox = prep
    lat, lon = np.radians(point[0]), _normalize_lon(np.radians(point[1]))

    # --- Fast bounding box rejection ---
    if not (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]):
        return False

    inside = False

    for idx in range(len(lat_arr)):
        lat1, lon1 = lat_arr[idx], lon_arr[idx]
        lat2, lon2 = lat_next[idx], lon_next[idx]

        # Check if edge crosses horizontal ray at point latitude
        if (lat1 > lat) != (lat2 > lat):
            # Linear interpolation in latitude
            t = (lat - lat1) / (lat2 - lat1)
            lon_cross = lon1 + t * (lon2 - lon1)
            lon_cross = _normalize_lon(lon_cross)

            if lon < lon_cross:
                inside = not inside

    return inside
