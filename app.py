# ============================================================
# URBAN LAND RECORD HARMONIZATION
# PART 1/5
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import geopandas as gpd
import tempfile
import os
import re

from difflib import SequenceMatcher
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix,
    classification_report
)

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
selected_page = re.sub(r"^[^A-Za-z0-9]+", "", str(render_sidebar() or "")).strip()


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

    # Preserve units implied by explicit source column names before
    # standardization renames them to the common "area" field.
    inferred_area_unit = None

    for column in df.columns:
        normalized = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )

        if normalized in {"area_sqm", "area_m2", "area_m²"}:
            inferred_area_unit = "sqm"
            break

        if normalized in {"area_sqft", "area_sq_ft", "area_ft2", "area_ft²"}:
            inferred_area_unit = "sqft"
            break

    df = standardize_columns(
        df.copy()
    )

    # Create unit column if missing. Use an explicit unit encoded in the
    # original column name when available; never guess for a generic "area".
    if "unit" not in df.columns:
        df["unit"] = inferred_area_unit or ""
    elif inferred_area_unit:
        blank_unit_mask = (
            df["unit"].isna()
            | df["unit"].astype(str).str.strip().str.lower().isin(
                ["", "nan", "none"]
            )
        )
        df.loc[blank_unit_mask, "unit"] = inferred_area_unit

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
    """Compare parcel IDs conservatively.

    Ignore formatting differences, but never infer identity
    from partial character similarity.
    """

    value1 = normalize_text(value1)
    value2 = normalize_text(value2)

    if not value1 or not value2:
        return 0.0

    if value1 == value2:
        return 1.0

    return 0.0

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
# COORDINATE VALIDATION + POLYGON OVERLAP
# ============================================================

def validate_coordinates(latitude, longitude):
    """Classify a coordinate pair without guessing missing values."""
    if pd.isna(latitude) or pd.isna(longitude):
        return "Missing"
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        return "Invalid"
    if not np.isfinite(latitude) or not np.isfinite(longitude):
        return "Invalid"
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        return "Invalid"
    return "Valid"


def prepare_geometries_for_overlap(source1, source2):
    """Project known-CRS polygon data to an equal-area CRS."""
    try:
        if (
            isinstance(source1, gpd.GeoDataFrame)
            and isinstance(source2, gpd.GeoDataFrame)
            and source1.crs is not None
            and source2.crs is not None
        ):
            return (
                source1.to_crs(epsg=6933).reset_index(drop=True),
                source2.to_crs(epsg=6933).reset_index(drop=True)
            )
    except Exception:
        pass
    return None, None


def calculate_polygon_overlap(geometry1, geometry2):
    """Return polygon intersection-over-union (%) or None if unavailable."""
    try:
        if geometry1 is None or geometry2 is None:
            return None
        if geometry1.is_empty or geometry2.is_empty:
            return None
        if not geometry1.is_valid:
            geometry1 = geometry1.buffer(0)
        if not geometry2.is_valid:
            geometry2 = geometry2.buffer(0)
        if geometry1.is_empty or geometry2.is_empty:
            return None
        union_area = geometry1.union(geometry2).area
        if union_area <= 0:
            return None
        return round(
            geometry1.intersection(geometry2).area / union_area * 100,
            2
        )
    except Exception:
        return None

# ============================================================
# COORDINATE PREPARATION
# ============================================================

def prepare_coordinates(df):

    df = df.copy()

    latitude_candidates = [
        "latitude", "lat", "y", "gps_lat", "lat_coord"
    ]
    longitude_candidates = [
        "longitude", "lon", "lng", "x", "gps_lon", "long_coord"
    ]

    latitude_column = next(
        (column for column in latitude_candidates if column in df.columns),
        None
    )
    longitude_column = next(
        (column for column in longitude_candidates if column in df.columns),
        None
    )

    if latitude_column is not None and longitude_column is not None:
        df["latitude"] = pd.to_numeric(
            df[latitude_column], errors="coerce"
        )
        df["longitude"] = pd.to_numeric(
            df[longitude_column], errors="coerce"
        )

    elif isinstance(df, gpd.GeoDataFrame) and "geometry" in df.columns:
        try:
            if df.crs is None:
                geographic_df = None
            else:
                geographic_df = df.to_crs(epsg=4326)

            if geographic_df is not None:
                points = geographic_df.geometry.representative_point()
                df["latitude"] = points.y
                df["longitude"] = points.x
            else:
                df["latitude"] = np.nan
                df["longitude"] = np.nan
        except Exception:
            df["latitude"] = np.nan
            df["longitude"] = np.nan
    else:
        df["latitude"] = np.nan
        df["longitude"] = np.nan

    df["Coordinate Status"] = [
        validate_coordinates(lat, lon)
        for lat, lon in zip(df["latitude"], df["longitude"])
    ]
    invalid_mask = df["Coordinate Status"] == "Invalid"
    df.loc[invalid_mask, ["latitude", "longitude"]] = np.nan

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

        coordinates["Coordinate Status"] = [
            validate_coordinates(lat, lon)
            for lat, lon in zip(
                coordinates["latitude"], coordinates["longitude"]
            )
        ]
        invalid_coordinate_mask = (
            coordinates["Coordinate Status"] == "Invalid"
        )
        coordinates.loc[
            invalid_coordinate_mask, ["latitude", "longitude"]
        ] = np.nan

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
                "longitude",
                "Coordinate Status"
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

        data["Coordinate Status"] = [
            validate_coordinates(lat, lon)
            for lat, lon in zip(data["latitude"], data["longitude"])
        ]

        invalid_coordinate_mask = (
            data["Coordinate Status"] == "Invalid"
        )
        data.loc[
            invalid_coordinate_mask, ["latitude", "longitude"]
        ] = np.nan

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
    parcel_score=None,
    geo_score=None
):
    return [
        float(owner_score),
        float(area_score)
    ]
# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

def load_matching_training_data():
    """Load and validate labeled parcel-pair examples."""

    training_file = "data/sample/matching_training.csv"

    if not os.path.exists(training_file):
        raise FileNotFoundError(
            "matching_training.csv not found in data/sample/"
        )

    training_data = pd.read_csv(training_file)

    features = [
        "owner_similarity",
        "area_similarity"
    ]
    required_columns = features + ["label"]

    missing_columns = [
        column for column in required_columns
        if column not in training_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Training file is missing: " + ", ".join(missing_columns)
        )

    for column in required_columns:
        training_data[column] = pd.to_numeric(
            training_data[column], errors="coerce"
        )

    if training_data.empty:
        raise ValueError("Training dataset is empty.")

    if training_data[required_columns].isna().any().any():
        raise ValueError(
            "Training data contains missing or invalid values."
        )

    for column in features:
        if not training_data[column].between(0, 1).all():
            raise ValueError(
                f"{column} values must be between 0 and 1."
            )

    if not training_data["label"].isin([0, 1]).all():
        raise ValueError("Training labels must contain only 0 or 1.")

    if training_data["label"].nunique() != 2:
        raise ValueError(
            "Training data must contain both match and non-match examples."
        )

    return training_data, features


def build_matching_model():
    """Create the shared Random Forest configuration."""

    return RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=2,
        random_state=42,
        class_weight="balanced"
    )


def evaluate_matching_model():
    """
    Evaluate with stratified out-of-fold predictions.

    Metrics are exploratory only when the labeled dataset is very small.
    """

    training_data, features = load_matching_training_data()
    X = training_data[features]
    y = training_data["label"].astype(int)

    class_counts = y.value_counts().to_dict()
    minimum_class_count = int(y.value_counts().min())

    if minimum_class_count < 2:
        raise ValueError(
            "At least two examples from each class are required "
            "for cross-validation."
        )

    folds = min(5, minimum_class_count)
    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=42
    )

    model = build_matching_model()

    # Out-of-fold probabilities: each row is predicted by a model
    # that was not trained on that row.
    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba"
    )

    # Labels are validated as 0/1, so sklearn returns columns in [0, 1] order.
    positive_probabilities = probabilities[:, 1]

    # Keep the same 0.60 threshold used by the live matching workflow.
    predictions = (positive_probabilities >= 0.60).astype(int)

    confusion = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    )

    duplicate_feature_rows = int(
        training_data.duplicated(subset=features, keep=False).sum()
    )

    contradictory_feature_groups = int(
        (
            training_data.groupby(features)["label"]
            .nunique()
            .gt(1)
        ).sum()
    )

    class_ratio = (
        max(class_counts.values()) / min(class_counts.values())
        if min(class_counts.values()) > 0 else None
    )

    return {
        "row_count": int(len(training_data)),
        "class_counts": {
            "Non-match (0)": int(class_counts.get(0, 0)),
            "Match (1)": int(class_counts.get(1, 0))
        },
        "features": features,
        "folds": folds,
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, positive_probabilities)),
        "confusion_matrix": confusion,
        "duplicate_feature_rows": duplicate_feature_rows,
        "contradictory_feature_groups": contradictory_feature_groups,
        "class_ratio": class_ratio,
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            target_names=["Non-match", "Match"],
            output_dict=True,
            zero_division=0
        )
    }


def train_matching_model():

    training_data, features = load_matching_training_data()
    X = training_data[features]
    y = training_data["label"].astype(int)

    # The model is intentionally constrained for the current small
    # proof-of-concept dataset. Cross-validation is shown separately;
    # this fitted model is used for live parcel-pair scoring.
    model = build_matching_model()
    model.fit(X, y)

    return model


# ============================================================
# ML PREDICTION
# ============================================================

def predict_match(
    model,
    owner_score,
    area_score,
    parcel_score,
    geo_score=None
):
    feature_values = create_features(
        owner_score,
        area_score
    )

    features = pd.DataFrame(
        [feature_values],
        columns=[
            "owner_similarity",
            "area_similarity"
        ]
    )

    probabilities = model.predict_proba(features)[0]
    positive_class_index = list(model.classes_).index(1)
    probability = float(probabilities[positive_class_index])

    prediction = 1 if probability >= 0.60 else 0

    return prediction, probability

# ============================================================
# FIND BEST MATCHES
# ============================================================
def find_matches(source1, source2):
    """
    Assign Source 2 parcels to Source 1 parcels globally.

    Each Source 2 parcel ID can be assigned at most once. Every Source 1
    record is returned, including records with no reliable match.
    """

    from scipy.optimize import linear_sum_assignment

    STRONG_THRESHOLD = 0.80
    POSSIBLE_THRESHOLD = 0.60
    UNMATCHED_SCORE = POSSIBLE_THRESHOLD + 1e-6
    INVALID_SCORE = -1e6

    result_columns = [
        "Source 1 Parcel",
        "Source 1 Owner",
        "Source 1 Area (m²)",
        "Source 2 Parcel",
        "Source 2 Owner",
        "Source 2 Area (m²)",
        "Owner Similarity (%)",
        "Area Similarity (%)",
        "Parcel ID Similarity (%)",
        "Geographic Similarity (%)",
        "Distance (m)",
        "Boundary Overlap (%)",
        "ML Probability (%)",
        "Final Match Score (%)",
        "ML Prediction"
    ]

    if source1 is None or source1.empty:
        return pd.DataFrame(columns=result_columns)

    # Treat repeated non-empty parcel IDs in Source 2 as the same parcel.
    # Rows without an ID remain separate candidates.
    source2_candidates = source2.copy().reset_index(drop=True)

    assignment_keys = []
    for position, parcel_id in enumerate(
        source2_candidates.get(
            "parcel_id",
            pd.Series([""] * len(source2_candidates))
        )
    ):
        normalized_id = normalize_text(parcel_id)
        assignment_keys.append(
            normalized_id if normalized_id else f"__missing_id_{position}"
        )

    source2_candidates["_assignment_key"] = assignment_keys
    source2_candidates = (
        source2_candidates
        .drop_duplicates(subset="_assignment_key", keep="first")
        .drop(columns="_assignment_key")
        .reset_index(drop=True)
    )

    source1 = source1.reset_index(drop=True)
    source2_candidates = source2_candidates.reset_index(drop=True)

    projected_source1, projected_source2 = prepare_geometries_for_overlap(
        source1, source2_candidates
    )

    if source2_candidates.empty:
        source2_count = 0
    else:
        source2_count = len(source2_candidates)

    model = train_matching_model()

    # One extra dummy column per Source 1 record permits every record
    # to remain unmatched without competing for a dummy assignment.
    score_matrix = np.full(
        (len(source1), source2_count + len(source1)),
        INVALID_SCORE,
        dtype=float
    )

    # Every dummy assignment represents "No Reliable Match".
    score_matrix[:, source2_count:] = UNMATCHED_SCORE

    candidate_details = {}

    for source1_position, row1 in source1.iterrows():

        for source2_position, row2 in source2_candidates.iterrows():

            owner_score = text_similarity(
                row1.get("owner_name", ""),
                row2.get("owner_name", "")
            )

            area_score = area_similarity(
                row1.get("area_sqm"),
                row2.get("area_sqm")
            )

            parcel_score = parcel_id_similarity(
                row1.get("parcel_id", ""),
                row2.get("parcel_id", "")
            )

            geo_score = calculate_geographic_similarity(
                row1.get("latitude"),
                row1.get("longitude"),
                row2.get("latitude"),
                row2.get("longitude")
            )

            distance_m = calculate_geographic_distance(
                row1.get("latitude"),
                row1.get("longitude"),
                row2.get("latitude"),
                row2.get("longitude")
            )

            boundary_overlap = None
            if (
                projected_source1 is not None
                and projected_source2 is not None
                and source1_position < len(projected_source1)
                and source2_position < len(projected_source2)
            ):
                boundary_overlap = calculate_polygon_overlap(
                    projected_source1.geometry.iloc[source1_position],
                    projected_source2.geometry.iloc[source2_position]
                )

            is_candidate = (
                owner_score >= 0.70
                or area_score >= 0.90
                or parcel_score >= 0.80
                or geo_score >= 0.80
            )

            if not is_candidate:
                continue

            _, ml_probability = predict_match(
                model,
                owner_score,
                area_score,
                parcel_score,
                geo_score
            )

            
            # Add geographic evidence to the deterministic evidence layer
            # only when valid coordinates / polygon geometry are available.
            if distance_m is not None and boundary_overlap is not None:
                evidence_score = (
                    0.30 * owner_score
                    + 0.30 * area_score
                    + 0.15 * parcel_score
                    + 0.15 * geo_score
                    + 0.10 * (boundary_overlap / 100.0)
                )
            elif distance_m is not None:
                evidence_score = (
                    0.35 * owner_score
                    + 0.35 * area_score
                    + 0.15 * parcel_score
                    + 0.15 * geo_score
                )
            else:
                evidence_score = (
                    0.40 * owner_score
                    + 0.40 * area_score
                    + 0.20 * parcel_score
                )

            final_score = (
                0.60 * ml_probability
                + 0.40 * evidence_score
            )

            # Only reliable candidates compete with the unmatched option.
            if final_score <= POSSIBLE_THRESHOLD:
                continue

            score_matrix[
                source1_position,
                source2_position
            ] = final_score

            candidate_details[
                (source1_position, source2_position)
            ] = {
                "owner_score": owner_score,
                "area_score": area_score,
                "parcel_score": parcel_score,
                "geo_score": geo_score,
                "distance_m": distance_m,
                "boundary_overlap": boundary_overlap,
                "ml_probability": ml_probability,
                "final_score": final_score
            }

    # Maximize the total score while enforcing one-to-one assignments.
    assigned_rows, assigned_columns = linear_sum_assignment(
        -score_matrix
    )

    assignments = dict(zip(assigned_rows, assigned_columns))
    results = []

    for source1_position, row1 in source1.iterrows():

        source2_position = assignments.get(source1_position)

        matched = (
            source2_position is not None
            and source2_position < source2_count
            and score_matrix[
                source1_position,
                source2_position
            ] > POSSIBLE_THRESHOLD
        )

        base_result = {
            "Source 1 Parcel": row1.get("parcel_id", "Unknown"),
            "Source 1 Owner": row1.get("owner_name", "Unknown"),
            "Source 1 Area (m²)": row1.get("area_sqm")
        }

        if not matched:
            base_result.update({
                "Source 2 Parcel": "No Reliable Match",
                "Source 2 Owner": "—",
                "Source 2 Area (m²)": None,
                "Owner Similarity (%)": 0.0,
                "Area Similarity (%)": 0.0,
                "Parcel ID Similarity (%)": 0.0,
                "Geographic Similarity (%)": 0.0,
                "Distance (m)": None,
                "Boundary Overlap (%)": None,
                "ML Probability (%)": 0.0,
                "Final Match Score (%)": 0.0,
                "ML Prediction": "No Reliable Match"
            })
            results.append(base_result)
            continue

        row2 = source2_candidates.iloc[source2_position]
        details = candidate_details[
            (source1_position, source2_position)
        ]
        final_score = details["final_score"]

        result_label = (
            "Strong Match"
            if final_score >= STRONG_THRESHOLD
            else "Possible Match"
        )

        base_result.update({
            "Source 2 Parcel": row2.get("parcel_id", "Unknown"),
            "Source 2 Owner": row2.get("owner_name", "Unknown"),
            "Source 2 Area (m²)": row2.get("area_sqm"),
            "Owner Similarity (%)": round(
                details["owner_score"] * 100, 2
            ),
            "Area Similarity (%)": round(
                details["area_score"] * 100, 2
            ),
            "Parcel ID Similarity (%)": round(
                details["parcel_score"] * 100, 2
            ),
            "Geographic Similarity (%)": round(
                details["geo_score"] * 100, 2
            ),
            "Distance (m)": (
                round(details["distance_m"], 2)
                if details["distance_m"] is not None else None
            ),
            "Boundary Overlap (%)": details["boundary_overlap"],
            "ML Probability (%)": round(
                details["ml_probability"] * 100, 2
            ),
            "Final Match Score (%)": round(
                final_score * 100, 2
            ),
            "ML Prediction": result_label
        })

        results.append(base_result)

    return pd.DataFrame(results, columns=result_columns)


# PART 4 — CONFLICT + ANOMALY + ANALYTICS
# ============================================================


# ============================================================
# ANOMALY SCORE
# ============================================================
def calculate_anomaly_score(row):

    source2_parcel = row.get("Source 2 Parcel")

    if (
        pd.isna(source2_parcel)
        or str(source2_parcel).strip()
        in {"", "—", "None", "No Reliable Match"}
    ):
        return None

    # Only use available and comparable evidence.
    evidence = {
        "Owner Similarity (%)": 0.40,
        "Area Similarity (%)": 0.40,
        "Geographic Similarity (%)": 0.20
    }

    evidence = {
        "Owner Similarity (%)": 0.40,
        "Area Similarity (%)": 0.40,
        "Geographic Similarity (%)": 0.20
    }

    weighted_score = 0.0
    available_weight = 0.0

    for column, weight in evidence.items():
        value = pd.to_numeric(row.get(column), errors="coerce")

        if pd.notna(value) and 0 <= value <= 100:
            weighted_score += float(value) * weight
            available_weight += weight

    if available_weight == 0:
        return None

    consistency = weighted_score / available_weight
    anomaly = 100 - consistency

    return round(max(0, min(100, anomaly)), 2)

    weighted_score = 0.0
    available_weight = 0.0

    for column, weight in evidence.items():

        value = pd.to_numeric(
            row.get(column),
            errors="coerce"
        )

        if pd.notna(value) and 0 <= value <= 100:

            weighted_score += float(value) * weight
            available_weight += weight

    if available_weight == 0:
        return None

    consistency = weighted_score / available_weight

    anomaly = 100 - consistency

    return round(
        max(0, min(100, anomaly)),
        2
    )

def get_anomaly_severity(anomaly_score):

    if anomaly_score is None or pd.isna(anomaly_score):
        return "Not Scored"

    if anomaly_score >= 80:
        return "Critical"

    if anomaly_score >= 60:
        return "High"

    if anomaly_score >= 40:
        return "Medium"

    return "Low"

# ============================================================
# OWNER NAME ABBREVIATION COMPATIBILITY
# ============================================================

def owner_names_abbreviation_compatible(name1, name2):
    """Allow token-by-token initials, without treating fuzzy names as equal."""
    def tokens(value):
        if value is None or pd.isna(value):
            return []
        return re.findall(r"\w+", str(value).casefold())

    first_tokens = tokens(name1)
    second_tokens = tokens(name2)

    if not first_tokens or not second_tokens:
        return False
    if len(first_tokens) != len(second_tokens):
        return False

    for first, second in zip(first_tokens, second_tokens):
        if first == second:
            continue
        if len(first) == 1 and second.startswith(first):
            continue
        if len(second) == 1 and first.startswith(second):
            continue
        return False

    return True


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

        source1_owner = row.get("Source 1 Owner", "")
        source2_owner = row.get("Source 2 Owner", "")

        abbreviation_compatible = owner_names_abbreviation_compatible(
            source1_owner,
            source2_owner
        )

        if (
            valid_match
            and pd.notna(owner_similarity)
            and owner_similarity < 80
        ):

            severity = (
                "High"
                if owner_similarity < 60
                else "Medium"
            )

            description = (
                "Owner names use abbreviations and require "
                "manual identity verification."
                if abbreviation_compatible
                else "Owner names have low similarity and require verification."
            )

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Owner Conflict",
                "Severity": severity,
                "Score": round(100 - owner_similarity, 2),
                "Anomaly Score (%)": anomaly_score,
                "Description": description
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
            and pd.notna(parcel_similarity_value)
            and pd.notna(final_score)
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

        distance_evidence = row.get("Distance (m)")
        geographic_evidence_available = (
            distance_evidence is not None
            and not pd.isna(distance_evidence)
        )

        if (
            valid_match
            and geographic_evidence_available
            and pd.notna(geographic_similarity)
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
        # PARCEL DISTANCE CONFLICT
        # ----------------------------------------------------

        distance_m = row.get("Distance (m)")
        distance_m = pd.to_numeric(distance_m, errors="coerce")

        if valid_match and pd.notna(distance_m) and distance_m > 1000:        
            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Long-Distance Parcel Conflict",
                "Severity": "High" if float(distance_m) > 2500 else "Medium",
                "Score": round(float(distance_m), 2),
                "Anomaly Score (%)": anomaly_score,
                "Description": (
                    f"Matched parcel centroids are {float(distance_m):.2f} metres apart."
                )
            })

        # ----------------------------------------------------
        # BOUNDARY OVERLAP CONFLICT
        # ----------------------------------------------------

        # ----------------------------------------------------
        # BOUNDARY OVERLAP CONFLICT
        # ----------------------------------------------------

        boundary_overlap = pd.to_numeric(
            row.get("Boundary Overlap (%)"),
            errors="coerce"
        )

        if (
            valid_match
            and pd.notna(boundary_overlap)
            and 0 <= boundary_overlap <= 100
            and boundary_overlap < 10
        ):
            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Low Boundary Overlap",
                "Severity": "High" if boundary_overlap < 1 else "Medium",
                "Score": round(100 - boundary_overlap, 2),
                "Anomaly Score (%)": anomaly_score,
                "Description": (
                    "Matched parcel polygons have less than 10% intersection-over-union."
                )
            })

        # ----------------------------------------------------
        # HIGH OVERALL ANOMALY
        # ----------------------------------------------------

        if (
            valid_match
            and anomaly_score is not None
            and pd.notna(anomaly_score)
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
    # ML MODEL EVALUATION
    # ============================================================

    st.markdown("### 🧪 ML Model Evaluation")

    try:
        evaluation = evaluate_matching_model()

        metric_columns = st.columns(5)

        metric_values = [
            ("Accuracy", evaluation["accuracy"]),
            ("Balanced Accuracy", evaluation["balanced_accuracy"]),
            ("Precision", evaluation["precision"]),
            ("Recall", evaluation["recall"]),
            ("F1 Score", evaluation["f1"])
        ]

        for column, (label, value) in zip(metric_columns, metric_values):
            column.metric(label, f"{value * 100:.1f}%")

        st.caption(
            f"{evaluation['folds']}-fold cross-validation | "
            f"{evaluation['row_count']} synthetic/labeled examples. "
            "Preliminary evaluation only; not real-world validation."
        )

        if evaluation["row_count"] < 100:
            st.warning(
                "Small dataset: these metrics cannot establish "
                "reliable performance on unseen land records."
            )

        with st.expander("View Confusion Matrix and Evaluation Details"):
            confusion_df = pd.DataFrame(
                evaluation["confusion_matrix"],
                index=["Actual non-match", "Actual match"],
                columns=["Predicted non-match", "Predicted match"]
            )

            st.dataframe(
                confusion_df,
                use_container_width=True
            )

            st.metric(
                "ROC-AUC",
                f"{evaluation['roc_auc'] * 100:.1f}%"
            )

    except Exception as evaluation_error:
        st.error(
            f"Evaluation error: {evaluation_error}"
        )

# ============================================================
# PART 5 — STREAMLIT APPLICATION INTERFACE
# ============================================================



if selected_page == "Dashboard":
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
    # MODEL EVALUATION + DATASET QUALITY
    # ============================================================
    
    st.header("🧪 ML Model Evaluation")
    
    st.caption(
        "Out-of-fold evaluation of the labeled parcel-pair dataset. "
        "These metrics are not a guarantee of real-world matching accuracy."
    )
    
    try:
        evaluation = evaluate_matching_model()
    
        metric_columns = st.columns(5)
        metric_values = [
            ("Accuracy", evaluation["accuracy"]),
            ("Balanced Accuracy", evaluation["balanced_accuracy"]),
            ("Precision", evaluation["precision"]),
            ("Recall", evaluation["recall"]),
            ("F1 Score", evaluation["f1"])
        ]
    
        for column, (label, value) in zip(metric_columns, metric_values):
            column.metric(label, f"{value * 100:.1f}%")
    
        st.caption(
            f"Evaluation method: {evaluation['folds']}-fold stratified "
            f"cross-validation · {evaluation['row_count']} labeled examples · "
            "0.60 match-probability threshold"
        )
    
        if evaluation["row_count"] < 100:
            st.warning(
                "Small dataset warning: the current labeled dataset is too small "
                "to support a reliable estimate of performance on unseen land records. "
                "Treat these scores as preliminary, not production validation."
            )
    
        if evaluation["duplicate_feature_rows"] > 0:
            st.warning(
                f"{evaluation['duplicate_feature_rows']} rows share feature "
                "combinations with another row. Check for duplicated training examples."
            )
    
        if evaluation["contradictory_feature_groups"] > 0:
            st.error(
                f"{evaluation['contradictory_feature_groups']} feature combination(s) "
                "have conflicting labels. Correct these labels before trusting evaluation."
            )
    
        quality_col1, quality_col2, quality_col3 = st.columns(3)
    
        quality_col1.metric(
            "Training Examples",
            evaluation["row_count"]
        )
        quality_col2.metric(
            "Non-match Examples",
            evaluation["class_counts"]["Non-match (0)"]
        )
        quality_col3.metric(
            "Match Examples",
            evaluation["class_counts"]["Match (1)"]
        )
    
        with st.expander("View evaluation details", expanded=False):
            st.markdown("**Confusion Matrix**")
            confusion_df = pd.DataFrame(
                evaluation["confusion_matrix"],
                index=["Actual non-match", "Actual match"],
                columns=["Predicted non-match", "Predicted match"]
            )
            st.dataframe(confusion_df, use_container_width=True)
    
            st.markdown("**Additional metric**")
            st.metric("ROC-AUC", f"{evaluation['roc_auc'] * 100:.1f}%")
    
            st.markdown("**Dataset quality checks**")
            quality_df = pd.DataFrame([
                {"Quality check": "Feature columns", "Result": ", ".join(evaluation["features"])},
                {"Quality check": "Duplicate feature rows", "Result": evaluation["duplicate_feature_rows"]},
                {"Quality check": "Contradictory feature groups", "Result": evaluation["contradictory_feature_groups"]},
                {"Quality check": "Majority/minority class ratio", "Result": round(evaluation["class_ratio"], 2)},
            ])
            st.dataframe(
                quality_df,
                hide_index=True,
                use_container_width=True
            )
    
            report_df = pd.DataFrame(
                evaluation["classification_report"]
            ).transpose()
            st.markdown("**Classification Report**")
            st.dataframe(
                report_df.round(3),
                use_container_width=True
            )
    
    except Exception as evaluation_error:
        st.error(
            "Model evaluation could not be completed: "
            + str(evaluation_error)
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



if selected_page == "Data Integration":

    st.header("📂 Data Integration")
    st.caption("Upload, validate, and harmonize land records from multiple sources.")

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
    



if selected_page == "Parcel Matching":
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


if selected_page == "Geospatial Intelligence":
    if (
        st.session_state["source1_data"] is None
        or st.session_state["source2_data"] is None
    ):
        st.info("Upload and process both land-record sources in Data Integration first.")
    else:
        st.header("🗺️ Geospatial Intelligence")

        source1_map = st.session_state["source1_data"].copy()
        source2_map = st.session_state["source2_data"].copy()

        st.markdown("### Coordinate Quality")
        quality_col1, quality_col2 = st.columns(2)

        for quality_col, source_data, source_label in [
            (quality_col1, source1_map, "Source 1"),
            (quality_col2, source2_map, "Source 2")
        ]:
            if "Coordinate Status" in source_data.columns:
                status_counts = source_data["Coordinate Status"].value_counts()
                quality_col.markdown(f"**{source_label}**")
                quality_col.metric("Valid", int(status_counts.get("Valid", 0)))
                quality_col.metric("Missing", int(status_counts.get("Missing", 0)))
                quality_col.metric("Invalid", int(status_counts.get("Invalid", 0)))
            else:
                quality_col.info(f"{source_label}: coordinate status unavailable.")

        source1_map = source1_map.dropna(subset=["latitude", "longitude"])
        source2_map = source2_map.dropna(subset=["latitude", "longitude"])

        if source1_map.empty and source2_map.empty:
            st.info("No valid latitude/longitude coordinates are available for mapping.")
        else:
            map_frames = []
            if not source1_map.empty:
                map_frames.append(source1_map[["latitude", "longitude"]])
            if not source2_map.empty:
                map_frames.append(source2_map[["latitude", "longitude"]])

            map_data = pd.concat(map_frames, ignore_index=True)
            st.map(map_data, latitude="latitude", longitude="longitude", zoom=12)

            st.caption(
                "Map displays validated parcel coordinates from both sources. "
                "Polygon overlap is calculated only when both datasets provide "
                "geometry with a known coordinate reference system (CRS)."
            )


if selected_page == "Conflicts & Anomalies":
    st.header("⚠️ Conflict & Anomaly Detection")
    conflicts = st.session_state.get("conflicts")

    if conflicts is None:
        st.info("Run Parcel Matching first. Conflict results will appear here.")
    elif conflicts.empty:
        st.success("✅ No significant conflicts detected.")
    else:
        st.warning(f"⚠️ {len(conflicts)} potential conflict(s) detected.")
        st.dataframe(conflicts, use_container_width=True, height=400)




if selected_page == "Local AI":
    st.header("🤖 Local AI Match Explanation")
    matches = st.session_state.get("matches")
    conflicts = st.session_state.get("conflicts")

    if matches is None or matches.empty:
        st.info("Run Parcel Matching first to enable parcel explanations.")
    else:
        parcel_options = matches["Source 1 Parcel"].astype(str).tolist()
        selected_parcel = st.selectbox(
            "Select a parcel to explain",
            parcel_options,
            key="ai_parcel_selector"
        )

        selected_rows = matches[
            matches["Source 1 Parcel"].astype(str) == selected_parcel
        ]

        if selected_rows.empty:
            st.warning("No matching record was found for this parcel.")
        else:
            selected_row = selected_rows.iloc[0]

            if (
                conflicts is not None
                and not conflicts.empty
                and "Parcel ID" in conflicts.columns
            ):
                parcel_conflicts = conflicts[
                    conflicts["Parcel ID"].astype(str) == selected_parcel
                ]
            else:
                parcel_conflicts = pd.DataFrame()

            if st.button(
                "✨ Generate Local AI Explanation",
                key="generate_ai_explanation"
            ):
                with st.spinner("Local AI is analyzing the parcel..."):
                    explanation = generate_local_explanation(
                        selected_parcel,
                        selected_row.to_dict(),
                        parcel_conflicts.to_dict(orient="records")
                    )
                st.write(explanation)



if selected_page == "Analytics":
    st.header("📊 Analytics")
    matches = st.session_state.get("matches")
    conflicts = st.session_state.get("conflicts")

    if matches is None or matches.empty:
        st.info("Run Parcel Matching first. Analytics will appear here.")
    else:
        show_analytics(matches, conflicts)
    


if selected_page == "Parcel Matching":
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
    



if selected_page == "Reports":
    st.header("📤 Export Results")
    if st.session_state.get("matches") is None or st.session_state["matches"].empty:
        st.info("Run Parcel Matching first. Downloadable reports will appear here.")
    else:
        # ============================================================
        # EXPORT RESULTS
        # ============================================================
    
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

        # --------------------------------------------------------
        # EXCEL EXPORT
        # --------------------------------------------------------

        st.markdown("### 📊 Complete Excel Report")

        try:
            from io import BytesIO

            excel_buffer = BytesIO()

            with pd.ExcelWriter(
                excel_buffer,
                engine="openpyxl"
            ) as writer:

                # PARCEL MATCHES
                export_matches = matches.copy()

                # Mark unavailable evidence for unmatched parcels as N/A
                unmatched = (
                    export_matches["ML Prediction"] == "No Reliable Match"
                )

                unavailable_columns = [
                    "Owner Similarity (%)",
                    "Area Similarity (%)",
                    "Parcel ID Similarity (%)",
                    "Geographic Similarity (%)",
                    "ML Probability (%)",
                    "Final Match Score (%)"
                ]

                for column in unavailable_columns:
                    if column in export_matches.columns:
                        export_matches.loc[unmatched, column] = None

                # Parcel ID similarity is not currently used as matching evidence.
                if "Parcel ID Similarity (%)" in export_matches.columns:
                    export_matches["Parcel ID Similarity (%)"] = None

                export_matches = export_matches.astype(object).where(
                    pd.notna(export_matches),
                    "N/A"
                )

                export_matches.to_excel(
                    writer,
                    sheet_name="Parcel Matches",
                    index=False
                )

                # CONFLICTS
                if conflicts is not None and not conflicts.empty:

                    export_conflicts = conflicts.copy()

                    export_conflicts = export_conflicts.astype(object).where(
                        pd.notna(export_conflicts),
                        "N/A"
                    )

                    export_conflicts.to_excel(
                        writer,
                        sheet_name="Conflicts",
                        index=False
                    )

                # SUMMARY
                numeric_scores = pd.to_numeric(
                    matches["Final Match Score (%)"],
                    errors="coerce"
                )

                average_score = (
                    round(numeric_scores.mean(), 2)
                    if numeric_scores.notna().any()
                    else "N/A"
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
                        int((matches["ML Prediction"] == "Strong Match").sum()),
                        int((matches["ML Prediction"] == "Possible Match").sum()),
                        int((matches["ML Prediction"] == "No Reliable Match").sum()),
                        average_score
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

            st.success("Complete report is ready for download.")

        except Exception as e:
            st.error(f"Excel export failed: {e}")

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
