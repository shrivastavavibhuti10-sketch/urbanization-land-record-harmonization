# ============================================================
# URBAN LAND RECORD HARMONIZATION
# PART 1/5
# ============================================================

import streamlit as st
import pandas as pd
import geopandas as gpd
import tempfile
import os
import re

from difflib import SequenceMatcher
from sklearn.ensemble import RandomForestClassifier

from local_genai import generate_local_explanation

from ui import apply_custom_css, render_sidebar



# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Urban Land Record Harmonization",
    page_icon="🌍",
    layout="wide"
)

apply_custom_css()
render_sidebar()


# ============================================================
# COLUMN STANDARDIZATION
# ============================================================

def standardize_columns(df):

    column_mapping = {

        "plot_no": "parcel_id",
        "plot_number": "parcel_id",
        "property_id": "parcel_id",
        "property_number": "parcel_id",
        "parcel_id": "parcel_id",

        "owner": "owner_name",
        "owner_name": "owner_name",
        "ownername": "owner_name",
        "name": "owner_name",

        "area": "area",
        "area_sqft": "area",
        "area_sqm": "area",
        "size": "area",

        "unit": "unit",
        "area_unit": "unit",
        "units": "unit"
    }

    new_columns = {}

    for column in df.columns:

        normalized = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        if normalized in column_mapping:

            new_columns[column] = column_mapping[
                normalized
            ]

    return df.rename(
        columns=new_columns
    )


# ============================================================
# AREA CONVERSION
# ============================================================

def convert_area_to_sqm(area, unit):

    try:

        if pd.isna(area):
            return None

        area_text = str(area).strip()

        area_text = area_text.replace(
            ",",
            ""
        )

        number_match = re.search(
            r"\d+(?:\.\d+)?",
            area_text
        )

        if not number_match:
            return None

        numeric_area = float(
            number_match.group()
        )

    except (
        ValueError,
        TypeError
    ):

        return None

    unit_text = str(
        unit
    ).strip().lower()

    if unit_text in [
        "",
        "nan",
        "none"
    ]:

        unit_text = area_text.lower()

    # Square metres

    if (
        unit_text in [
            "sq.m",
            "sqm",
            "square meter",
            "square meters",
            "m2",
            "m²"
        ]
        or "sq.m" in unit_text
    ):

        return numeric_area

    # Square feet

    if (
        unit_text in [
            "sq.ft",
            "sqft",
            "square feet",
            "square foot",
            "ft2",
            "ft²"
        ]
        or "sq.ft" in unit_text
    ):

        return numeric_area * 0.092903

    # Hectares

    if (
        unit_text in [
            "hectare",
            "hectares",
            "ha"
        ]
        or "hectare" in unit_text
    ):

        return numeric_area * 10000

    # Acres

    if (
        unit_text in [
            "acre",
            "acres",
            "ac"
        ]
        or "acre" in unit_text
    ):

        return numeric_area * 4046.856422

    return None


# ============================================================
# FILE LOADING
# ============================================================

def load_file(uploaded_file):

    file_name = uploaded_file.name

    extension = os.path.splitext(
        file_name
    )[1].lower()

    if extension == ".csv":

        return pd.read_csv(
            uploaded_file
        )

    if extension == ".xlsx":

        return pd.read_excel(
            uploaded_file
        )

    if extension == ".geojson":

        return gpd.read_file(
            uploaded_file
        )

    if extension == ".zip":

        with tempfile.TemporaryDirectory() as temp_dir:

            zip_path = os.path.join(
                temp_dir,
                file_name
            )

            with open(
                zip_path,
                "wb"
            ) as file:

                file.write(
                    uploaded_file.getbuffer()
                )

            return gpd.read_file(
                f"zip://{zip_path}"
            )

    raise ValueError(
        "Unsupported file format"
    )


# ============================================================
# PREPROCESS DATA
# ============================================================

def preprocess_data(df):

    df = standardize_columns(
        df.copy()
    )

    # Create unit column if missing

    if "unit" not in df.columns:

        df["unit"] = ""

    # Create required columns if missing

    if "parcel_id" not in df.columns:

        df["parcel_id"] = ""

    if "owner_name" not in df.columns:

        df["owner_name"] = ""

    # Convert area

    if "area" in df.columns:

        df["area_sqm"] = df.apply(
            lambda row:
            convert_area_to_sqm(
                row["area"],
                row["unit"]
            ),
            axis=1
        )

        df["area_sqm"] = df[
            "area_sqm"
        ].round(2)

    else:

        df["area_sqm"] = None

    return df

    # ============================================================
# PART 2 — SIMILARITY + GEOSPATIAL FUNCTIONS
# ============================================================


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):

    if pd.isna(value):
        return ""

    return (
        str(value)
        .lower()
        .strip()
        .replace(".", "")
        .replace(",", "")
        .replace("-", "")
        .replace("_", "")
    )


# ============================================================
# TEXT SIMILARITY
# ============================================================

def text_similarity(value1, value2):

    value1 = normalize_text(
        value1
    )

    value2 = normalize_text(
        value2
    )

    if not value1 or not value2:
        return 0.0

    return SequenceMatcher(
        None,
        value1,
        value2
    ).ratio()


# ============================================================
# PARCEL ID SIMILARITY
# ============================================================

def parcel_id_similarity(value1, value2):

    value1 = normalize_text(
        value1
    )

    value2 = normalize_text(
        value2
    )

    if not value1 or not value2:
        return 0.0

    # Exact match

    if value1 == value2:
        return 1.0

    # Numeric portions

    digits1 = "".join(
        char
        for char in value1
        if char.isdigit()
    )

    digits2 = "".join(
        char
        for char in value2
        if char.isdigit()
    )

    # Same numeric parcel number

    if (
        digits1
        and digits2
        and digits1 == digits2
    ):
        return 0.95

    return SequenceMatcher(
        None,
        value1,
        value2
    ).ratio()


# ============================================================
# AREA SIMILARITY
# ============================================================

def area_similarity(area1, area2):

    try:

        area1 = float(area1)
        area2 = float(area2)

    except (
        ValueError,
        TypeError
    ):

        return 0.0

    if area1 <= 0 or area2 <= 0:
        return 0.0

    difference = abs(
        area1 - area2
    )

    average_area = (
        area1 + area2
    ) / 2

    percentage_difference = (
        difference / average_area
    )

    similarity = (
        1 - percentage_difference
    )

    return max(
        0.0,
        min(
            1.0,
            similarity
        )
    )


# ============================================================
# HAVERSINE DISTANCE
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

    earth_radius_km = 6371.0

    lat1 = radians(
        float(lat1)
    )

    lon1 = radians(
        float(lon1)
    )

    lat2 = radians(
        float(lat2)
    )

    lon2 = radians(
        float(lon2)
    )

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

    return (
        earth_radius_km * c
    )


# ============================================================
# GEOGRAPHIC SIMILARITY
# ============================================================

def calculate_geographic_similarity(
    lat1,
    lon1,
    lat2,
    lon2,
    max_distance_km=5.0
):

    try:

        if (
            pd.isna(lat1)
            or pd.isna(lon1)
            or pd.isna(lat2)
            or pd.isna(lon2)
        ):
            return 0.0

        distance = calculate_distance_km(
            lat1,
            lon1,
            lat2,
            lon2
        )

        if distance >= max_distance_km:
            return 0.0

        similarity = (
            1
            -
            (
                distance
                /
                max_distance_km
            )
        )

        return max(
            0.0,
            min(
                1.0,
                similarity
            )
        )

    except (
        ValueError,
        TypeError
    ):

        return 0.0

# ============================================================
# GEOGRAPHIC DISTANCE
# ============================================================

def calculate_geographic_distance(
    lat1,
    lon1,
    lat2,
    lon2
):

    try:

        if (
            pd.isna(lat1)
            or pd.isna(lon1)
            or pd.isna(lat2)
            or pd.isna(lon2)
        ):
            return None

        return calculate_distance_km(
            lat1,
            lon1,
            lat2,
            lon2
        ) * 1000

    except (
        ValueError,
        TypeError
    ):

        return None

# ============================================================
# COORDINATE PREPARATION
# ============================================================

def prepare_coordinates(df):

    df = df.copy()

    latitude_candidates = [
        "latitude",
        "lat",
        "y",
        "gps_lat",
        "lat_coord"
    ]

    longitude_candidates = [
        "longitude",
        "lon",
        "lng",
        "x",
        "gps_lon",
        "long_coord"
    ]

    latitude_column = next(
        (
            column
            for column in latitude_candidates
            if column in df.columns
        ),
        None
    )

    longitude_column = next(
        (
            column
            for column in longitude_candidates
            if column in df.columns
        ),
        None
    )

    if (
        latitude_column is not None
        and
        longitude_column is not None
    ):

        df["latitude"] = pd.to_numeric(
            df[latitude_column],
            errors="coerce"
        )

        df["longitude"] = pd.to_numeric(
            df[longitude_column],
            errors="coerce"
        )

        return df

    if (
        isinstance(
            df,
            gpd.GeoDataFrame
        )
        and
        "geometry" in df.columns
    ):

        try:

            if df.crs is not None:

                df = df.to_crs(
                    epsg=4326
                )

            points = (
                df.geometry
                .representative_point()
            )

            df["latitude"] = points.y
            df["longitude"] = points.x

        except Exception:

            df["latitude"] = None
            df["longitude"] = None

        return df

    df["latitude"] = None
    df["longitude"] = None

    return df


# ============================================================
# ATTACH PARCEL COORDINATES
# ============================================================

def attach_parcel_coordinates(
    data,
    coordinate_file
):

    if coordinate_file is None:
        return data

    try:

        file_name = coordinate_file.name

        if file_name.lower().endswith(
            ".csv"
        ):

            coordinates = pd.read_csv(
                coordinate_file
            )

        else:

            coordinates = pd.read_excel(
                coordinate_file
            )

        coordinates = standardize_columns(
            coordinates
        )

        required = [
            "parcel_id",
            "latitude",
            "longitude"
        ]

        missing = [
            column
            for column in required
            if column not in coordinates.columns
        ]

        if missing:

            st.warning(
                "Coordinate file is missing: "
                + ", ".join(missing)
            )

            return data

        coordinates = coordinates[
            required
        ].copy()

        coordinates["latitude"] = pd.to_numeric(
            coordinates["latitude"],
            errors="coerce"
        )

        coordinates["longitude"] = pd.to_numeric(
            coordinates["longitude"],
            errors="coerce"
        )

        data["_parcel_key"] = (
            data["parcel_id"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(
                "-",
                "",
                regex=False
            )
        )

        coordinates["_parcel_key"] = (
            coordinates["parcel_id"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace(
                "-",
                "",
                regex=False
            )
        )

        coordinates = coordinates.drop_duplicates(
            subset="_parcel_key"
        )

        data = data.drop(
            columns=[
                "latitude",
                "longitude"
            ],
            errors="ignore"
        )

        data = data.merge(
            coordinates[
                [
                    "_parcel_key",
                    "latitude",
                    "longitude"
                ]
            ],
            on="_parcel_key",
            how="left"
        )

        data = data.drop(
            columns="_parcel_key",
            errors="ignore"
        )

        return data

    except Exception as error:

        st.warning(
            "Could not attach coordinates: "
            + str(error)
        )

        return data

        # ============================================================
# PART 3 — RANDOM FOREST + HYBRID ML MATCHING
# ============================================================


# ============================================================
# ML FEATURE ENGINEERING
# ============================================================

def create_features(
    owner_score,
    area_score,
    parcel_score,
    geo_score
):

    area_difference = (
        1 - area_score
    )

    exact_owner_match = (
        1
        if owner_score >= 0.999
        else 0
    )

    strong_parcel_id_match = (
        1
        if parcel_score >= 0.95
        else 0
    )

    strong_geographic_match = (
        1
        if geo_score >= 0.80
        else 0
    )

    return [
        owner_score,
        area_score,
        area_difference,
        parcel_score,
        geo_score,
        exact_owner_match,
        strong_parcel_id_match,
        strong_geographic_match
    ]


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def train_matching_model():

    training_file = (
        "data/sample/matching_training.csv"
    )

    if not os.path.exists(
        training_file
    ):

        raise FileNotFoundError(
            "matching_training.csv not found in "
            "data/sample/"
        )

    training_data = pd.read_csv(
        training_file
    )

    required_columns = [
        "owner_similarity",
        "area_similarity",
        "parcel_similarity",
        "label"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in training_data.columns
    ]

    if missing_columns:

        raise ValueError(
            "Training file is missing: "
            +
            ", ".join(
                missing_columns
            )
        )

    training_data[
        "area_difference"
    ] = (
        1
        -
        training_data[
            "area_similarity"
        ]
    )

    training_data[
        "exact_owner_match"
    ] = (
        training_data[
            "owner_similarity"
        ]
        >= 0.999
    ).astype(int)

    training_data[
        "strong_parcel_id_match"
    ] = (
        training_data[
            "parcel_similarity"
        ]
        >= 0.95
    ).astype(int)

    # Geographic feature

    if "geo_similarity" in training_data.columns:

        training_data[
            "geo_similarity"
        ] = pd.to_numeric(
            training_data[
                "geo_similarity"
            ],
            errors="coerce"
        ).fillna(0)

    else:

        training_data[
            "geo_similarity"
        ] = 0.0

    training_data[
        "strong_geographic_match"
    ] = (
        training_data[
            "geo_similarity"
        ]
        >= 0.80
    ).astype(int)

    features = [
        "owner_similarity",
        "area_similarity",
        "area_difference",
        "parcel_similarity",
        "geo_similarity",
        "exact_owner_match",
        "strong_parcel_id_match",
        "strong_geographic_match"
    ]

    X = training_data[
        features
    ]

    y = training_data[
        "label"
    ]

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(
        X,
        y
    )

    return model


# ============================================================
# ML PREDICTION
# ============================================================

def predict_match(
    model,
    owner_score,
    area_score,
    parcel_score,
    geo_score
):

    feature_values = create_features(
        owner_score,
        area_score,
        parcel_score,
        geo_score
    )

    features = pd.DataFrame(
        [feature_values],
        columns=[
            "owner_similarity",
            "area_similarity",
            "area_difference",
            "parcel_similarity",
            "geo_similarity",
            "exact_owner_match",
            "strong_parcel_id_match",
            "strong_geographic_match"
        ]
    )

    probability = model.predict_proba(
        features
    )[0][1]

    prediction = (
        1
        if probability >= 0.60
        else 0
    )

    return (
        prediction,
        probability
    )


# ============================================================
# FIND BEST MATCHES
# ============================================================
def find_matches(source1, source2):

    results = []

    model = train_matching_model()

    STRONG_THRESHOLD = 0.80
    POSSIBLE_THRESHOLD = 0.60

    for _, row1 in source1.iterrows():

        best_match = None
        best_final_score = -1

        for _, row2 in source2.iterrows():

            # Owner similarity
            owner_score = text_similarity(
                row1.get("owner_name", ""),
                row2.get("owner_name", "")
            )

            # Area similarity
            area_score = area_similarity(
                row1.get("area_sqm"),
                row2.get("area_sqm")
            )

            # Parcel ID similarity
            parcel_score = parcel_id_similarity(
                row1.get("parcel_id", ""),
                row2.get("parcel_id", "")
            )

            # Geographic similarity
            geo_score = calculate_geographic_similarity(
                row1.get("latitude"),
                row1.get("longitude"),
                row2.get("latitude"),
                row2.get("longitude")
            )

            # Candidate filtering
            strong_candidate = (
                owner_score >= 0.70
                or area_score >= 0.90
                or parcel_score >= 0.80
                or geo_score >= 0.80
            )

            if not strong_candidate:
                continue

            # ML probability
            _, ml_probability = predict_match(
                model,
                owner_score,
                area_score,
                parcel_score,
                geo_score
            )

            # Evidence score
            evidence_score = (
                0.40 * owner_score
                + 0.40 * area_score
                + 0.20 * parcel_score
            )

            # Final score
            final_score = (
                0.60 * ml_probability
                + 0.40 * evidence_score
            )

            # Keep best match
            if final_score > best_final_score:

                best_final_score = final_score

                best_match = {

                    "Source 1 Parcel":
                        row1.get(
                            "parcel_id",
                            "Unknown"
                        ),

                    "Source 1 Owner":
                        row1.get(
                            "owner_name",
                            "Unknown"
                        ),

                    "Source 1 Area (m²)":
                        row1.get(
                            "area_sqm"
                        ),

                    "Source 2 Parcel":
                        row2.get(
                            "parcel_id",
                            "Unknown"
                        ),

                    "Source 2 Owner":
                        row2.get(
                            "owner_name",
                            "Unknown"
                        ),

                    "Source 2 Area (m²)":
                        row2.get(
                            "area_sqm"
                        ),

                    "Owner Similarity (%)":
                        round(
                            owner_score * 100,
                            2
                        ),

                    "Area Similarity (%)":
                        round(
                            area_score * 100,
                            2
                        ),

                    "Parcel ID Similarity (%)":
                        round(
                            parcel_score * 100,
                            2
                        ),

                    "Geographic Similarity (%)":
                        round(
                            geo_score * 100,
                            2
                        ),

                    "ML Probability (%)":
                        round(
                            ml_probability * 100,
                            2
                        ),

                    "Final Match Score (%)":
                        round(
                            final_score * 100,
                            2
                        )
                }

        # Classification
        if best_match is not None:

            if best_final_score >= STRONG_THRESHOLD:

                result = "Strong Match"

            elif best_final_score >= POSSIBLE_THRESHOLD:

                result = "Possible Match"

            else:

                result = "No Reliable Match"

                best_match[
                    "Source 2 Parcel"
                ] = "No Reliable Match"

                best_match[
                    "Source 2 Owner"
                ] = "—"

                best_match[
                    "Source 2 Area (m²)"
                ] = None

            best_match[
                "ML Prediction"
            ] = result

            results.append(
                best_match
            )

    return pd.DataFrame(results)

# PART 4 — CONFLICT + ANOMALY + ANALYTICS
# ============================================================


# ============================================================
# ANOMALY SCORE
# ============================================================

def calculate_anomaly_score(row):

    owner = float(
        row.get(
            "Owner Similarity (%)",
            0
        )
    )

    area = float(
        row.get(
            "Area Similarity (%)",
            0
        )
    )

    parcel = float(
        row.get(
            "Parcel ID Similarity (%)",
            0
        )
    )

    geographic = float(
        row.get(
            "Geographic Similarity (%)",
            0
        )
    )

    consistency = (
        0.30 * owner
        +
        0.30 * area
        +
        0.20 * parcel
        +
        0.20 * geographic
    )

    anomaly = (
        100 - consistency
    )

    return round(
        max(
            0,
            min(
                100,
                anomaly
            )
        ),
        2
    )


# ============================================================
# ANOMALY SEVERITY
# ============================================================

def get_anomaly_severity(
    anomaly_score
):

    if anomaly_score >= 80:
        return "Critical"

    if anomaly_score >= 60:
        return "High"

    if anomaly_score >= 40:
        return "Medium"

    return "Low"


# ============================================================
# CONFLICT DETECTION
# ============================================================

def detect_conflicts(
    matches
):

    conflicts = []

    if (
        matches is None
        or matches.empty
    ):

        return pd.DataFrame()

    for _, row in matches.iterrows():

        parcel_id = row.get(
            "Source 1 Parcel",
            "Unknown"
        )

        source2_parcel = str(
            row.get(
                "Source 2 Parcel",
                ""
            )
        ).strip()

        owner_similarity = float(
            row.get(
                "Owner Similarity (%)",
                0
            )
        )

        area_similarity_value = float(
            row.get(
                "Area Similarity (%)",
                0
            )
        )

        parcel_similarity_value = float(
            row.get(
                "Parcel ID Similarity (%)",
                0
            )
        )

        geographic_similarity = float(
            row.get(
                "Geographic Similarity (%)",
                0
            )
        )

        final_score = float(
            row.get(
                "Final Match Score (%)",
                0
            )
        )

        anomaly_score = (
            calculate_anomaly_score(
                row
            )
        )

        anomaly_severity = (
            get_anomaly_severity(
                anomaly_score
            )
        )

        valid_match = (
            source2_parcel
            not in [
                "",
                "—",
                "None",
                "No Reliable Match"
            ]
        )

        # ----------------------------------------------------
        # OWNER CONFLICT
        # ----------------------------------------------------

        if (
            valid_match
            and owner_similarity < 80
        ):

            severity = (
                "High"
                if owner_similarity < 60
                else "Medium"
            )

            conflicts.append({

                "Parcel ID":
                    parcel_id,

                "Conflict Type":
                    "Owner Conflict",

                "Severity":
                    severity,

                "Score":
                    round(
                        100 - owner_similarity,
                        2
                    ),

                "Anomaly Score (%)":
                    anomaly_score,

                "Description":
                    "Owner names have low similarity."
            })

        # ----------------------------------------------------
        # AREA CONFLICT
        # ----------------------------------------------------

        if (
            valid_match
            and area_similarity_value < 90
        ):

            severity = (
                "High"
                if area_similarity_value < 70
                else "Medium"
            )

            conflicts.append({

                "Parcel ID":
                    parcel_id,

                "Conflict Type":
                    "Area Conflict",

                "Severity":
                    severity,

                "Score":
                    round(
                        100 - area_similarity_value,
                        2
                    ),

                "Anomaly Score (%)":
                    anomaly_score,

                "Description":
                    "Recorded parcel areas differ significantly."
            })

        # ----------------------------------------------------
        # SMART PARCEL ID CONFLICT
        # ----------------------------------------------------

        if (
            valid_match
            and parcel_similarity_value < 50
            and final_score < 70
        ):

            conflicts.append({

                "Parcel ID":
                    parcel_id,

                "Conflict Type":
                    "Parcel ID Conflict",

                "Severity":
                    "Medium",

                "Score":
                    round(
                        100 - parcel_similarity_value,
                        2
                    ),

                "Anomaly Score (%)":
                    anomaly_score,

                "Description":
                    "Parcel identifiers show a substantial "
                    "mismatch and other matching evidence "
                    "is also weak."
            })

        # ----------------------------------------------------
        # GEOSPATIAL CONFLICT
        # ----------------------------------------------------

        if (
            valid_match
            and geographic_similarity < 50
        ):

            conflicts.append({

                "Parcel ID":
                    parcel_id,

                "Conflict Type":
                    "Geospatial Conflict",

                "Severity":
                    "High",

                "Score":
                    round(
                        100 - geographic_similarity,
                        2
                    ),

                "Anomaly Score (%)":
                    anomaly_score,

                "Description":
                    "Matched parcels have weak geographic proximity."
            })

        # ----------------------------------------------------
        # HIGH OVERALL ANOMALY
        # ----------------------------------------------------

        if (
            valid_match
            and anomaly_score >= 60
        ):

            conflicts.append({

                "Parcel ID":
                    parcel_id,

                "Conflict Type":
                    "Overall Data Anomaly",

                "Severity":
                    anomaly_severity,

                "Score":
                    anomaly_score,

                "Anomaly Score (%)":
                    anomaly_score,

                "Description":
                    "Multiple evidence signals indicate "
                    "a potentially inconsistent parcel record."
            })

    return pd.DataFrame(
        conflicts
    )


# ============================================================
# ADD ANOMALY SCORE TO MATCH RESULTS
# ============================================================

def add_anomaly_scores(
    matches
):

    if (
        matches is None
        or matches.empty
    ):

        return matches

    matches = matches.copy()

    matches[
        "Anomaly Score (%)"
    ] = matches.apply(
        calculate_anomaly_score,
        axis=1
    )

    matches[
        "Anomaly Severity"
    ] = matches[
        "Anomaly Score (%)"
    ].apply(
        get_anomaly_severity
    )

    return matches


# ============================================================
# ANALYTICS
# ============================================================
def show_analytics(
    matches,
    conflicts
):

    st.subheader(
        "📊 Analytics Dashboard"
    )

    if (
        matches is None
        or matches.empty
    ):

        st.info(
            "No matching data available for analytics."
        )

        return

    total = len(matches)

    strong = int(
        (
            matches["ML Prediction"]
            == "Strong Match"
        ).sum()
    )

    possible = int(
        (
            matches["ML Prediction"]
            == "Possible Match"
        ).sum()
    )

    no_match = int(
        (
            matches["ML Prediction"]
            == "No Reliable Match"
        ).sum()
    )

    average_score = round(
        matches[
            "Final Match Score (%)"
        ].mean(),
        2
    )

    # ============================================================
    # KEY METRICS
    # ============================================================

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Parcels",
            total
        )

    with col2:
        st.metric(
            "Strong Matches",
            strong
        )

    with col3:
        st.metric(
            "Possible Matches",
            possible
        )

    with col4:
        st.metric(
            "No Reliable Match",
            no_match
        )

    with col5:
        st.metric(
            "Average Match Score",
            f"{average_score}%"
        )

    # ============================================================
    # MATCH DISTRIBUTION
    # ============================================================

    st.markdown(
        "### 📈 Match Distribution"
    )

    distribution = pd.DataFrame({
        "Category": [
            "Strong Match",
            "Possible Match",
            "No Reliable Match"
        ],
        "Count": [
            strong,
            possible,
            no_match
        ]
    })

    st.bar_chart(
        distribution.set_index(
            "Category"
        )
    )

    # ============================================================
    # SIMILARITY ANALYSIS
    # ============================================================

    st.markdown(
        "### 🔍 Similarity Analysis"
    )

    similarity_columns = [
        "Owner Similarity (%)",
        "Area Similarity (%)",
        "Parcel ID Similarity (%)",
        "Geographic Similarity (%)"
    ]

    available_columns = [
        column
        for column in similarity_columns
        if column in matches.columns
    ]

    if available_columns:

        similarity_data = (
            matches[
                available_columns
            ]
            .mean()
            .round(2)
        )

        st.bar_chart(
            similarity_data
        )

    # ============================================================
    # SCORE DISTRIBUTION
    # ============================================================

    st.markdown(
        "### 🎯 Final Match Scores"
    )

    if "Final Match Score (%)" in matches.columns:

        score_data = matches[
            [
                "Source 1 Parcel",
                "Final Match Score (%)"
            ]
        ].set_index(
            "Source 1 Parcel"
        )

        st.bar_chart(
            score_data
        )

    # ============================================================
    # CONFLICT ANALYSIS
    # ============================================================

    st.markdown(
        "### ⚠️ Conflict Analysis"
    )

    if (
        conflicts is not None
        and not conflicts.empty
        and "Conflict Type" in conflicts.columns
    ):

        conflict_counts = (
            conflicts[
                "Conflict Type"
            ]
            .value_counts()
        )

        st.bar_chart(
            conflict_counts
        )

        st.metric(
            "Total Conflicts",
            len(conflicts)
        )

    else:

        st.success(
            "✅ No conflicts detected."
        )

    # ============================================================
    # DATA QUALITY INSIGHTS
    # ============================================================

    st.markdown(
        "### 🧠 Data Quality Insights"
    )

    if average_score >= 80:

        st.success(
            "High overall matching confidence."
        )

    elif average_score >= 60:

        st.warning(
            "Moderate matching confidence. "
            "Some parcels require verification."
        )

    else:

        st.error(
            "Low matching confidence. "
            "Manual verification is recommended."
        )

    if no_match > 0:

        st.warning(
            f"{no_match} parcel(s) require manual review."
        )

    if (
        conflicts is not None
        and not conflicts.empty
    ):

        st.warning(
            f"{len(conflicts)} potential conflict(s) "
            "were detected."
        )

# ============================================================
# PART 5 — STREAMLIT APPLICATION INTERFACE
# ============================================================


# ============================================================
# HEADER
# ============================================================

st.title(
    "🌍 Urban Land Record Harmonization"
)

st.write(
    "Automated integration and intelligent harmonization "
    "of multi-source geospatial land records using "
    "Machine Learning and Geospatial Intelligence."
)

st.info(
    "Data Integration → Schema Harmonization → "
    "Unit Harmonization → Feature Engineering → "
    "ML Parcel Matching → Geospatial Analysis → "
    "Conflict Detection"
)


# ============================================================
# PIPELINE
# ============================================================

st.markdown(
    """
### Project Pipeline

1. 📥 Upload land records
2. 🔄 Harmonize schemas
3. 📐 Convert areas to m²
4. 🤖 ML parcel matching
5. 🗺️ Geospatial intelligence
6. ⚠️ Conflict detection
7. 📊 Analytics
8. 📤 Export results
"""
)


# ============================================================
# SESSION STATE
# ============================================================

if "source1_data" not in st.session_state:

    st.session_state[
        "source1_data"
    ] = None


if "source2_data" not in st.session_state:

    st.session_state[
        "source2_data"
    ] = None


if "matches" not in st.session_state:

    st.session_state[
        "matches"
    ] = None


if "conflicts" not in st.session_state:

    st.session_state[
        "conflicts"
    ] = None


# ============================================================
# FILE UPLOAD
# ============================================================
# ============================================================
# UPLOAD LAND RECORDS — GLASS CARD
# ============================================================
# ============================================================
# UPLOAD LAND RECORDS
# ============================================================

st.markdown(
    """
    <div class="glass-card">
        <div class="glass-card-title">
            📂 Upload Land Records
        </div>
        <div class="glass-card-subtitle">
            Upload Source 1 and Source 2 land records
            for automated integration and harmonization.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:

    source1_file = st.file_uploader(
        "Source 1",
        type=[
            "csv",
            "xlsx",
            "geojson",
            "zip"
        ],
        key="source1_uploader"
    )


with col2:

    source2_file = st.file_uploader(
        "Source 2",
        type=[
            "csv",
            "xlsx",
            "geojson",
            "zip"
        ],
        key="source2_uploader"
    )

# ============================================================
# OPTIONAL COORDINATES
# ============================================================
# ============================================================
# OPTIONAL COORDINATES
# ============================================================

st.subheader(
    "🗺️ Optional Parcel Coordinates"
)

st.caption(
    "Upload latitude and longitude data to enable "
    "geographic similarity, spatial analysis, and map intelligence."
)

coord_col1, coord_col2 = st.columns(2)

with coord_col1:

    source1_coordinates = st.file_uploader(
        "Source 1 Coordinates",
        type=[
            "csv",
            "xlsx"
        ],
        key="coordinates1_uploader"
    )

with coord_col2:

    source2_coordinates = st.file_uploader(
        "Source 2 Coordinates",
        type=[
            "csv",
            "xlsx"
        ],
        key="coordinates2_uploader"
    )


# ============================================================
# PROCESS FILES
# ============================================================
# ============================================================
# PROCESS FILES
# ============================================================

# ============================================================
# PROCESS FILES
# ============================================================

if (
    source1_file is not None
    and
    source2_file is not None
):

    try:

        source1 = load_file(
            source1_file
        )

        source2 = load_file(
            source2_file
        )

        source1 = preprocess_data(
            source1
        )

        source2 = preprocess_data(
            source2
        )

        # Prepare geometry / coordinates

        source1 = prepare_coordinates(
            source1
        )

        source2 = prepare_coordinates(
            source2
        )

        # Attach optional coordinate files

        if source1_coordinates is not None:

            source1 = attach_parcel_coordinates(
                source1,
                source1_coordinates
            )

        if source2_coordinates is not None:

            source2 = attach_parcel_coordinates(
                source2,
                source2_coordinates
            )

        # Store processed data

        st.session_state[
            "source1_data"
        ] = source1

        st.session_state[
            "source2_data"
        ] = source2

        st.success(
            "Land records processed successfully."
        )

    except Exception as error:

        st.error(
            "Unable to process sources: "
            + str(error)
        )


# ============================================================
# HARMONIZED DATA PREVIEW
# ============================================================

if (
    st.session_state[
        "source1_data"
    ] is not None
    and
    st.session_state[
        "source2_data"
    ] is not None
):

    st.header(
        "📋 Harmonized Data Preview"
    )

    preview_col1, preview_col2 = st.columns(2)

    with preview_col1:

        st.subheader(
            "Source 1"
        )

        st.dataframe(
            st.session_state[
                "source1_data"
            ],
            use_container_width=True
        )

    with preview_col2:

        st.subheader(
            "Source 2"
        )

        st.dataframe(
            st.session_state[
                "source2_data"
            ],
            use_container_width=True
        )


# ============================================================
# MATCHING BUTTON
# ============================================================

if (
    st.session_state[
        "source1_data"
    ] is not None
    and
    st.session_state[
        "source2_data"
    ] is not None
):

    st.header(
        "🤖 Intelligent Parcel Matching"
    )

    if st.button(
        "🔍 Find Matching Parcels",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Running ML and geospatial matching..."
            ):

                matches = find_matches(
                    st.session_state[
                        "source1_data"
                    ],
                    st.session_state[
                        "source2_data"
                    ]
                )

                matches = add_anomaly_scores(
                    matches
                )

                st.session_state["matches"] = matches

                conflicts = detect_conflicts(
                    matches
                )

                st.session_state[
                    "matches"
                ] = matches

                st.session_state[
                    "conflicts"
                ] = conflicts

            st.success(
                "Parcel matching completed successfully."
            )

        except Exception as error:

            st.error(
                "Matching failed: "
                + str(error)
            )


# ============================================================
# MATCHING RESULTS
# ============================================================

if (
    st.session_state[
        "matches"
    ] is not None
):

    matches = st.session_state[
        "matches"
    ]

    st.header(
        "🤖 ML-Based Parcel Matching"
    )

    st.dataframe(
        matches,
        use_container_width=True,
        height=450
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    st.subheader(
        "📈 ML Matching Summary"
    )

    total = len(
        matches
    )

    strong = int(
        (
            matches[
                "ML Prediction"
            ]
            == "Strong Match"
        ).sum()
    )

    possible = int(
        (
            matches[
                "ML Prediction"
            ]
            == "Possible Match"
        ).sum()
    )

    no_reliable = int(
        (
            matches[
                "ML Prediction"
            ]
            == "No Reliable Match"
        ).sum()
    )

    average_score = round(
        matches[
            "Final Match Score (%)"
        ].mean(),
        2
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:

        st.metric(
            "Total Parcels",
            total
        )

    with c2:

        st.metric(
            "Strong Matches",
            strong
        )

    with c3:

        st.metric(
            "Possible Matches",
            possible
        )

    with c4:

        st.metric(
            "No Reliable Match",
            no_reliable
        )

    with c5:

        st.metric(
            "Average Match Score",
            f"{average_score}%"
        )
# ============================================================
# LOCAL AI MATCH EXPLANATION
# ============================================================

st.header(
    "🤖 Local AI Match Explanation"
)

if "matches" in st.session_state:

    matches = st.session_state["matches"]

    if matches is not None and not matches.empty:

        parcel_list = (
            matches["Source 1 Parcel"]
            .astype(str)
            .tolist()
        )

        selected_parcel = st.selectbox(
            "Select a parcel",
            parcel_list,
            key="ai_parcel"
        )

        selected_match = matches[
            matches["Source 1 Parcel"].astype(str)
            == selected_parcel
        ].iloc[0]

        if st.button(
            "✨ Explain Match",
            key="explain_match"
        ):

            prompt = f"""
You are an expert land-record harmonization assistant.

Analyze this parcel matching result.

Source 1 Parcel: {selected_match.get("Source 1 Parcel")}
Source 1 Owner: {selected_match.get("Source 1 Owner")}
Source 1 Area: {selected_match.get("Source 1 Area (m²)")}

Source 2 Parcel: {selected_match.get("Source 2 Parcel")}
Source 2 Owner: {selected_match.get("Source 2 Owner")}
Source 2 Area: {selected_match.get("Source 2 Area (m²)")}

Owner Similarity: {selected_match.get("Owner Similarity (%)")}%
Area Similarity: {selected_match.get("Area Similarity (%)")}%
Parcel ID Similarity: {selected_match.get("Parcel ID Similarity (%)")}%
Geographic Similarity: {selected_match.get("Geographic Similarity (%)")}%
ML Probability: {selected_match.get("ML Probability (%)")}%
Final Prediction: {selected_match.get("ML Prediction")}

Explain why this parcel was matched.
Mention supporting evidence and possible conflicts.
Give a concise professional recommendation.
"""

            try:

                import subprocess

                result = subprocess.run(
                    [
                        "ollama",
                        "run",
                        "llama3.2:3b"
                    ],
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=60
                )

                if result.returncode == 0:

                    st.success(
                        "Local AI analysis completed."
                    )

                    import re

                    clean_output = re.sub(
                        r'\x1b\[[0-9;?]*[A-Za-z]',
                        '',
                        result.stdout
                        )

                    st.write(clean_output)
                    
                else:

                    st.error(
                        "Ollama could not generate "
                        "the explanation."
                    )

                    st.code(
                        result.stderr
                    )

            except Exception as e:

                st.error(
                    f"Local AI error: {e}"
                )

    else:

        st.info(
            "Run parcel matching first."
        )

else:

    st.info(
        "Run parcel matching first."
    )

# ============================================================
# GEOSPATIAL MAP
# ============================================================

if (
    st.session_state["source1_data"] is not None
    and
    st.session_state["source2_data"] is not None
):

    st.header("🗺️ Geospatial Intelligence")

    source1_map = st.session_state[
        "source1_data"
    ].copy()

    source2_map = st.session_state[
        "source2_data"
    ].copy()

    # Keep only valid coordinates

    source1_map = source1_map.dropna(
        subset=[
            "latitude",
            "longitude"
        ]
    )

    source2_map = source2_map.dropna(
        subset=[
            "latitude",
            "longitude"
        ]
    )

    if (
        source1_map.empty
        and
        source2_map.empty
    ):

        st.info(
            "No valid latitude/longitude coordinates "
            "are available for mapping."
        )

    else:

        # Create map dataframe

        map_frames = []

        if not source1_map.empty:

            map_frames.append(
                source1_map[
                    [
                        "latitude",
                        "longitude"
                    ]
                ]
            )

        if not source2_map.empty:

            map_frames.append(
                source2_map[
                    [
                        "latitude",
                        "longitude"
                    ]
                ]
            )

        map_data = pd.concat(
            map_frames,
            ignore_index=True
        )

        st.map(
            map_data,
            latitude="latitude",
            longitude="longitude",
            zoom=12
        )

        st.caption(
            "Map displays available parcel coordinates "
            "from both sources."
        )
# ============================================================
# CONFLICT & ANOMALY SECTION
# ============================================================
# ============================================================
# CONFLICT & ANOMALY SECTION
# ============================================================

if st.session_state["conflicts"] is not None:

    conflicts = st.session_state["conflicts"]

    st.header(
        "⚠️ Conflict & Anomaly Detection"
    )

    if conflicts.empty:

        st.success(
            "✅ No significant conflicts detected."
        )

    else:

        st.warning(
            f"⚠️ {len(conflicts)} potential conflict(s) detected."
        )

        st.dataframe(
            conflicts,
            use_container_width=True,
            height=400
        )


# ============================================================
# LOCAL AI MATCH EXPLANATION
# ============================================================

if st.session_state["matches"] is not None:

    matches = st.session_state["matches"]

    conflicts = st.session_state["conflicts"]

    st.subheader(
        "🤖 Local AI Match Explanation"
    )

    parcel_options = matches[
        "Source 1 Parcel"
    ].astype(str).tolist()

    selected_parcel = st.selectbox(
        "Select a parcel to explain",
        parcel_options,
        key="ai_parcel_selector"
    )

    selected_row = matches[
        matches["Source 1 Parcel"].astype(str)
        == selected_parcel
    ].iloc[0]

    if (
        conflicts is not None
        and not conflicts.empty
        and "Parcel ID" in conflicts.columns
    ):

        parcel_conflicts = conflicts[
            conflicts["Parcel ID"].astype(str)
            == selected_parcel
        ]

    else:

        parcel_conflicts = pd.DataFrame()

    if st.button(
        "✨ Generate Local AI Explanation",
        key="generate_ai_explanation"
    ):

        with st.spinner(
            "Local AI is analyzing the parcel..."
        ):

            explanation = generate_local_explanation(
                selected_parcel,
                selected_row.to_dict(),
                parcel_conflicts.to_dict(
                    orient="records"
                )
            )

        st.write(
            explanation
        )
# ============================================================
# ANALYTICS
# ============================================================

if (
    st.session_state[
        "matches"
    ] is not None
):

    show_analytics(
        st.session_state[
            "matches"
        ],
        st.session_state[
            "conflicts"
        ]
    )

    # ============================================================
# PARCEL SEARCH & DRILL-DOWN
# ============================================================

if st.session_state["matches"] is not None:

    st.header("🔎 Parcel Search & Drill-down")

    matches = st.session_state["matches"]

    parcel_ids = (
        matches["Source 1 Parcel"]
        .astype(str)
        .tolist()
    )

    selected_parcel = st.selectbox(
        "Search Parcel",
        parcel_ids,
        key="parcel_search"
    )

    parcel_result = matches[
        matches["Source 1 Parcel"].astype(str)
        == selected_parcel
    ]

    if not parcel_result.empty:

        row = parcel_result.iloc[0]

        st.markdown("### 📋 Parcel Details")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Source 1 Parcel",
                row.get("Source 1 Parcel", "—")
            )

            st.metric(
                "Source 1 Owner",
                row.get("Source 1 Owner", "—")
            )

        with c2:
            st.metric(
                "Source 2 Parcel",
                row.get("Source 2 Parcel", "—")
            )

            st.metric(
                "Source 2 Owner",
                row.get("Source 2 Owner", "—")
            )

        with c3:
            st.metric(
                "Final Match Score",
                f"{row.get('Final Match Score (%)', 0)}%"
            )

            st.metric(
                "Prediction",
                row.get("ML Prediction", "—")
            )

        st.markdown("### 📊 Matching Evidence")

        evidence_columns = [
            "Owner Similarity (%)",
            "Area Similarity (%)",
            "Parcel ID Similarity (%)",
            "Geographic Similarity (%)",
            "ML Probability (%)",
            "Final Match Score (%)"
        ]

        available = [
            column
            for column in evidence_columns
            if column in row.index
        ]

        if available:

            evidence = pd.DataFrame({
                "Feature": available,
                "Score": [
                    row[column]
                    for column in available
                ]
            })

            st.dataframe(
                evidence,
                use_container_width=True,
                hide_index=True
            )

        # --------------------------------------------------------
        # CONFLICTS FOR SELECTED PARCEL
        # --------------------------------------------------------

        conflicts = st.session_state["conflicts"]

        if (
            conflicts is not None
            and not conflicts.empty
            and "Parcel ID" in conflicts.columns
        ):

            parcel_conflicts = conflicts[
                conflicts["Parcel ID"].astype(str)
                == selected_parcel
            ]

            if not parcel_conflicts.empty:

                st.markdown(
                    "### ⚠️ Parcel Conflicts"
                )

                st.dataframe(
                    parcel_conflicts,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.success(
                    "✅ No conflicts detected for this parcel."
                )


# ============================================================
# EXPORT
# ============================================================
# ============================================================
# EXPORT
# ============================================================

if st.session_state["matches"] is not None:

    st.header("📤 Export Results")

    matches = st.session_state["matches"]
    conflicts = st.session_state["conflicts"]

    # --------------------------------------------------------
    # CSV EXPORTS
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        matches_csv = (
            matches
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            "⬇️ Download Matching Results",
            data=matches_csv,
            file_name="harmonized_matching_results.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:

        if (
            conflicts is not None
            and not conflicts.empty
        ):

            conflicts_csv = (
                conflicts
                .to_csv(index=False)
                .encode("utf-8")
            )

            st.download_button(
                "⬇️ Download Conflict Report",
                data=conflicts_csv,
                file_name="land_record_conflict_report.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.info(
                "No conflicts available for export."
            )

    # --------------------------------------------------------
    # EXCEL EXPORT
    # --------------------------------------------------------

    st.markdown(
        "### 📊 Complete Excel Report"
    )

    try:

        from io import BytesIO

        excel_buffer = BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            matches.to_excel(
                writer,
                sheet_name="Parcel Matches",
                index=False
            )

            if (
                conflicts is not None
                and not conflicts.empty
            ):

                conflicts.to_excel(
                    writer,
                    sheet_name="Conflicts",
                    index=False
                )

            summary = pd.DataFrame({
                "Metric": [
                    "Total Parcels",
                    "Strong Matches",
                    "Possible Matches",
                    "No Reliable Match",
                    "Average Match Score"
                ],
                "Value": [
                    len(matches),
                    int(
                        (
                            matches["ML Prediction"]
                            == "Strong Match"
                        ).sum()
                    ),
                    int(
                        (
                            matches["ML Prediction"]
                            == "Possible Match"
                        ).sum()
                    ),
                    int(
                        (
                            matches["ML Prediction"]
                            == "No Reliable Match"
                        ).sum()
                    ),
                    round(
                        matches[
                            "Final Match Score (%)"
                        ].mean(),
                        2
                    )
                ]
            })

            summary.to_excel(
                writer,
                sheet_name="Summary",
                index=False
            )

        excel_buffer.seek(0)

        st.download_button(
            "📥 Download Complete Excel Report",
            data=excel_buffer,
            file_name="urban_land_harmonization_report.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            use_container_width=True
        )

        st.success(
            "Complete report is ready for download."
        )

    except Exception as e:

        st.error(
            f"Excel export failed: {e}"
        )
# ============================================================
# FOOTER
# ============================================================

st.markdown(
    "---"
)

st.caption(
    "Urban Land Record Harmonization | "
    "Machine Learning + Geospatial Intelligence | "
    "Local Processing | No External API"
)

