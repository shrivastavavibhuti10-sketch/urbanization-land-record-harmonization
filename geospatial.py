import pandas as pd
import geopandas as gpd


# ============================================================
# LOAD PARCEL COORDINATES
# ============================================================

def load_parcel_coordinates(
    file_path="data/sample/parcel_coordinates.csv"
):

    coordinates = pd.read_csv(
        file_path
    )

    coordinates["parcel_id"] = (
        coordinates["parcel_id"]
        .astype(str)
        .str.strip()
    )

    coordinates["latitude"] = pd.to_numeric(
        coordinates["latitude"],
        errors="coerce"
    )

    coordinates["longitude"] = pd.to_numeric(
        coordinates["longitude"],
        errors="coerce"
    )

    return coordinates


# ============================================================
# ATTACH COORDINATES TO LAND RECORDS
# ============================================================

def attach_coordinates(
    land_records,
    coordinates
):

    data = land_records.copy()

    data["parcel_id"] = (
        data["parcel_id"]
        .astype(str)
        .str.strip()
    )

    data = data.merge(
        coordinates,
        on="parcel_id",
        how="left"
    )

    return data


# ============================================================
# CREATE GEODATAFRAME
# ============================================================

def create_geodataframe(
    data
):

    if (
        "latitude" not in data.columns
        or
        "longitude" not in data.columns
    ):

        return None

    valid_data = data.dropna(
        subset=[
            "latitude",
            "longitude"
        ]
    ).copy()

    if valid_data.empty:

        return None

    geo_data = gpd.GeoDataFrame(
        valid_data,
        geometry=gpd.points_from_xy(
            valid_data["longitude"],
            valid_data["latitude"]
        ),
        crs="EPSG:4326"
    )

    return geo_data


# ============================================================
# CALCULATE DISTANCE BETWEEN PARCELS
# ============================================================

def calculate_distance_km(
    lat1,
    lon1,
    lat2,
    lon2
):

    from math import (
        radians,
        sin,
        cos,
        sqrt,
        atan2
    )

    earth_radius = 6371.0

    lat1 = radians(lat1)
    lon1 = radians(lon1)

    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        +
        cos(lat1)
        *
        cos(lat2)
        *
        sin(dlon / 2) ** 2
    )

    c = 2 * atan2(
        sqrt(a),
        sqrt(1 - a)
    )

    return earth_radius * c


# ============================================================
# ADD GEOSPATIAL FEATURES
# ============================================================

def add_geospatial_features(
    data
):

    result = data.copy()

    if (
        "latitude" not in result.columns
        or
        "longitude" not in result.columns
    ):

        return result

    valid_latitude = pd.to_numeric(
        result["latitude"],
        errors="coerce"
    )

    valid_longitude = pd.to_numeric(
        result["longitude"],
        errors="coerce"
    )

    result["latitude"] = valid_latitude
    result["longitude"] = valid_longitude

    # Geographic validity

    result["valid_coordinates"] = (
        result["latitude"].between(
            -90,
            90
        )
        &
        result["longitude"].between(
            -180,
            180
        )
    )

    return result

    # ============================================================
# CREATE MAP DATA
# ============================================================

def get_map_data(data):

    if not isinstance(data, pd.DataFrame):
        return pd.DataFrame()

    required = [
        "latitude",
        "longitude"
    ]

    if not all(
        column in data.columns
        for column in required
    ):
        return pd.DataFrame()

    map_data = data[
        ["latitude", "longitude"]
    ].copy()

    map_data["latitude"] = pd.to_numeric(
        map_data["latitude"],
        errors="coerce"
    )

    map_data["longitude"] = pd.to_numeric(
        map_data["longitude"],
        errors="coerce"
    )

    map_data = map_data.dropna()

    return map_data

    # ============================================================
# GEOSPATIAL MATCHING FEATURE
# ============================================================

def calculate_geographic_distance(
    lat1,
    lon1,
    lat2,
    lon2
):

    try:

        lat1 = float(lat1)
        lon1 = float(lon1)
        lat2 = float(lat2)
        lon2 = float(lon2)

    except (ValueError, TypeError):

        return None

    if any(
        value != value
        for value in [
            lat1,
            lon1,
            lat2,
            lon2
        ]
    ):

        return None

    from math import radians, sin, cos, sqrt, atan2

    earth_radius = 6371000

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        +
        cos(lat1)
        * cos(lat2)
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(
        sqrt(a),
        sqrt(1 - a)
    )

    return earth_radius * c


def calculate_geographic_similarity(
    lat1,
    lon1,
    lat2,
    lon2
):

    distance = calculate_geographic_distance(
        lat1,
        lon1,
        lat2,
        lon2
    )

    if distance is None:
        return 0.0

    # 100% at the same location,
    # gradually decreasing with distance.

    similarity = 1 / (
        1 + distance / 100
    )

    return max(
        0.0,
        min(
            1.0,
            similarity
        )
    )