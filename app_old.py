import streamlit as st
import pandas as pd
import geopandas as gpd
import tempfile
import os
import re
import math

from difflib import SequenceMatcher
from sklearn.ensemble import RandomForestClassifier

# Optional geospatial helper module
try:
    from geospatial import (
        load_parcel_coordinates,
        attach_coordinates,
        create_geodataframe,
        add_geospatial_features,
        get_map_data,
        calculate_geographic_similarity
    )
    GEOSPATIAL_MODULE_AVAILABLE = True

except Exception:
    GEOSPATIAL_MODULE_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Urban Land Harmonization",
    page_icon="🌍",
    layout="wide"
)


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
        "units": "unit",

        "latitude": "latitude",
        "lat": "latitude",

        "longitude": "longitude",
        "lon": "longitude",
        "lng": "longitude"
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

        area_text = str(
            area
        ).strip().replace(
            ",",
            ""
        )

        match = re.search(
            r"\d+(?:\.\d+)?",
            area_text
        )

        if not match:
            return None

        numeric_area = float(
            match.group()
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

    if (
        unit_text in [
            "hectare",
            "hectares",
            "ha"
        ]
        or "hectare" in unit_text
    ):

        return numeric_area * 10000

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
# LOAD FILE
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

    elif extension == ".xlsx":

        return pd.read_excel(
            uploaded_file
        )

    elif extension == ".geojson":

        return gpd.read_file(
            uploaded_file
        )

    elif extension == ".zip":

        with tempfile.TemporaryDirectory() as temp_dir:

            zip_path = os.path.join(
                temp_dir,
                file_name
            )

            with open(
                zip_path,
                "wb"
            ) as f:

                f.write(
                    uploaded_file.getbuffer()
                )

            return gpd.read_file(
                f"zip://{zip_path}"
            )

    else:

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

    if "unit" not in df.columns:

        df["unit"] = ""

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

    if "parcel_id" not in df.columns:

        df["parcel_id"] = ""

    if "owner_name" not in df.columns:

        df["owner_name"] = ""

    return df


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

def text_similarity(
    value1,
    value2
):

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

def parcel_id_similarity(
    value1,
    value2
):

    value1 = normalize_text(
        value1
    )

    value2 = normalize_text(
        value2
    )

    if not value1 or not value2:

        return 0.0

    if value1 == value2:

        return 1.0

    digits1 = "".join(
        c for c in value1
        if c.isdigit()
    )

    digits2 = "".join(
        c for c in value2
        if c.isdigit()
    )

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

def area_similarity(
    area1,
    area2
):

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

    similarity = (
        1 -
        difference /
        average_area
    )

    return max(
        0.0,
        min(
            1.0,
            similarity
        )
    )


# ============================================================
# GEOGRAPHIC SIMILARITY FALLBACK
# ============================================================

def geographic_similarity(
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

        lat1 = math.radians(
            float(lat1)
        )

        lon1 = math.radians(
            float(lon1)
        )

        lat2 = math.radians(
            float(lat2)
        )

        lon2 = math.radians(
            float(lon2)
        )

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            math.sin(dlat / 2) ** 2
            +
            math.cos(lat1)
            *
            math.cos(lat2)
            *
            math.sin(dlon / 2) ** 2
        )

        distance = (
            6371
            *
            2
            *
            math.asin(
                math.sqrt(a)
            )
        )

        if distance >= max_distance_km:

            return 0.0

        return max(
            0.0,
            1 -
            distance /
            max_distance_km
        )

    except (
        ValueError,
        TypeError
    ):

        return 0.0


# ============================================================
# ML FEATURE ENGINEERING
# ============================================================

def create_features(
    owner_score,
    area_score,
    parcel_score,
    geo_score=0.0
):

    area_difference = (
        1 - area_score
    )

    exact_owner_match = (
        1
        if owner_score >= 0.999
        else 0
    )

    strong_parcel_match = (
        1
        if parcel_score >= 0.95
        else 0
    )

    return [
        owner_score,
        area_score,
        area_difference,
        parcel_score,
        exact_owner_match,
        strong_parcel_match,
        geo_score
    ]


# ============================================================
# TRAIN LOCAL RANDOM FOREST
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

    data = pd.read_csv(
        training_file
    )

    required = [
        "owner_similarity",
        "area_similarity",
        "parcel_similarity",
        "label"
    ]

    missing = [
        c for c in required
        if c not in data.columns
    ]

    if missing:

        raise ValueError(
            "Training file is missing: "
            + ", ".join(missing)
        )

    data["area_difference"] = (
        1 -
        data["area_similarity"]
    )

    data["exact_owner_match"] = (
        data["owner_similarity"]
        >= 0.999
    ).astype(int)

    data["strong_parcel_id_match"] = (
        data["parcel_similarity"]
        >= 0.95
    ).astype(int)

    # Geographic feature is optional in the
    # existing training CSV. Use 0 when absent.

    if "geo_similarity" not in data.columns:

        data["geo_similarity"] = 0.0

    features = [
        "owner_similarity",
        "area_similarity",
        "area_difference",
        "parcel_similarity",
        "exact_owner_match",
        "strong_parcel_id_match",
        "geo_similarity"
    ]

    X = data[
        features
    ]

    y = data[
        "label"
    ]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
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
    geo_score=0.0
):

    values = create_features(
        owner_score,
        area_score,
        parcel_score,
        geo_score
    )

    features = pd.DataFrame(
        [values],
        columns=[
            "owner_similarity",
            "area_similarity",
            "area_difference",
            "parcel_similarity",
            "exact_owner_match",
            "strong_parcel_id_match",
            "geo_similarity"
        ]
    )

    probabilities = model.predict_proba(
        features
    )[0]

    if len(probabilities) == 1:

        probability = float(
            probabilities[0]
        )

    else:

        probability = float(
            probabilities[1]
        )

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
# HYBRID ML + EVIDENCE + GEOSPATIAL INTELLIGENCE
# ============================================================

def find_matches(source1, source2):

    results = []

    # --------------------------------------------------------
    # Train local Random Forest
    # --------------------------------------------------------

    model = train_matching_model()

    STRONG_THRESHOLD = 0.80
    POSSIBLE_THRESHOLD = 0.60

    for _, row1 in source1.iterrows():

        best_match = None
        best_final_score = -1

        for _, row2 in source2.iterrows():

            # =================================================
            # 1. OWNER SIMILARITY
            # =================================================

            owner_score = text_similarity(
                row1.get(
                    "owner_name",
                    ""
                ),
                row2.get(
                    "owner_name",
                    ""
                )
            )

            # =================================================
            # 2. AREA SIMILARITY
            # =================================================

            area_score = area_similarity(
                row1.get(
                    "area_sqm"
                ),
                row2.get(
                    "area_sqm"
                )
            )

            # ===============================================
            # 3. PARCEL ID SIMILARITY
            # =================================================

            parcel_score = parcel_id_similarity(
                row1.get(
                    "parcel_id",
                    ""
                ),
                row2.get(
                    "parcel_id",
                    ""
                )
            )

            # =================================================
            # 4. GEOGRAPHIC SIMILARITY
            # =================================================

            geo_score = geographic_similarity(
                row1.get(
                    "latitude"
                ),
                row1.get(
                    "longitude"
                ),
                row2.get(
                    "latitude"
                ),
                row2.get(
                    "longitude"
                )
            )

            # =================================================
            # 5. ML PROBABILITY
            # =================================================

            _, ml_probability = predict_match(
                model,
                owner_score,
                area_score,
                parcel_score,
                geo_score
            )

            # =================================================
            # 6. EVIDENCE SCORE
            # =================================================

            evidence_score = (
                0.35 * owner_score
                +
                0.30 * area_score
                +
                0.20 * parcel_score
                +
                0.15 * geo_score
            )

            # =================================================
            # 7. FINAL HYBRID SCORE
            # =================================================

            final_score = (
                0.60 * ml_probability
                +
                0.40 * evidence_score
            )

            # =================================================
            # KEEP BEST MATCH
            # =================================================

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

        # =====================================================
        # FINAL CLASSIFICATION
        # =====================================================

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

    return pd.DataFrame(
        results
    )


# ============================================================
# CONFLICT / ANOMALY DETECTION
# ============================================================
# ============================================================
# CONFLICT & ANOMALY DETECTION
# ============================================================

def detect_conflicts(matches):

    conflicts = []

    if matches is None or matches.empty:
        return pd.DataFrame()

    for _, row in matches.iterrows():

        parcel_id = row.get(
            "Source 1 Parcel",
            "Unknown"
        )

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

        final_score_value = float(
            row.get(
                "Final Match Score (%)",
                0
            )
        )

        source2_parcel = str(
            row.get(
                "Source 2 Parcel",
                ""
            )
        ).strip()

        # ----------------------------------------------------
        # OWNER CONFLICT
        # ----------------------------------------------------

        if (
            source2_parcel
            not in [
                "",
                "—",
                "None",
                "No Reliable Match"
            ]
            and owner_similarity < 80
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Owner Conflict",
                "Severity": (
                    "High"
                    if owner_similarity < 60
                    else "Medium"
                ),
                "Score": round(
                    100 - owner_similarity,
                    2
                ),
                "Description":
                    "Owner names have low similarity."
            })

        # ----------------------------------------------------
        # AREA CONFLICT
        # ----------------------------------------------------

        if (
            source2_parcel
            not in [
                "",
                "—",
                "None",
                "No Reliable Match"
            ]
            and area_similarity_value < 90
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Area Conflict",
                "Severity": (
                    "High"
                    if area_similarity_value < 70
                    else "Medium"
                ),
                "Score": round(
                    100 - area_similarity_value,
                    2
                ),
                "Description":
                    "Recorded parcel areas differ significantly."
            })

        # ----------------------------------------------------
        # SMART PARCEL ID CONFLICT
        # ----------------------------------------------------

        if (
            source2_parcel
            not in [
                "",
                "—",
                "None",
                "No Reliable Match"
            ]
            and parcel_similarity_value < 50
            and final_score_value < 70
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Parcel ID Conflict",
                "Severity": "Medium",
                "Score": round(
                    100 - parcel_similarity_value,
                    2
                ),
                "Description":
                    "Parcel identifiers show a substantial "
                    "mismatch and other matching evidence "
                    "is also weak."
            })

        # ----------------------------------------------------
        # GEOSPATIAL CONFLICT
        # ----------------------------------------------------

        if (
            source2_parcel
            not in [
                "",
                "—",
                "None",
                "No Reliable Match"
            ]
            and geographic_similarity < 50
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Geospatial Conflict",
                "Severity": "High",
                "Score": round(
                    100 - geographic_similarity,
                    2
                ),
                "Description":
                    "Matched parcels have weak geographic proximity."
            })

    return pd.DataFrame(
        conflicts
    )

# ============================================================
# LOCAL GENAI EXPLANATION ENGINE
# ============================================================

def generate_local_explanation(row):

    result = row.get(
        "ML Prediction",
        "Unknown"
    )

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

    geo = float(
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

    explanation = []

    explanation.append(
        f"Prediction: {result}."
    )

    explanation.append(
        f"Final match score is {final_score:.2f}%."
    )

    # --------------------------------------------------------
    # Owner reasoning
    # --------------------------------------------------------

    if owner >= 90:

        explanation.append(
            "Owner names are highly similar."
        )

    elif owner >= 60:

        explanation.append(
            "Owner names show moderate similarity."
        )

    else:

        explanation.append(
            "Owner names show a significant difference."
        )

    # --------------------------------------------------------
    # Area reasoning
    # --------------------------------------------------------

    if area >= 90:

        explanation.append(
            "Recorded land areas are very close."
        )

    elif area >= 70:

        explanation.append(
            "Recorded land areas have moderate similarity."
        )

    else:

        explanation.append(
            "Recorded land areas differ significantly."
        )

    # --------------------------------------------------------
    # Parcel ID reasoning
    # --------------------------------------------------------

    if parcel >= 90:

        explanation.append(
            "Parcel identifiers show a strong relationship."
        )

    elif parcel >= 60:

        explanation.append(
            "Parcel identifiers show partial similarity."
        )

    else:

        explanation.append(
            "Parcel identifiers are substantially different."
        )

    # --------------------------------------------------------
    # Geographic reasoning
    # --------------------------------------------------------

    if geo >= 90:

        explanation.append(
            "The parcels are geographically very close."
        )

    elif geo >= 60:

        explanation.append(
            "The parcels have reasonable geographic proximity."
        )

    elif geo > 0:

        explanation.append(
            "The parcels have relatively low geographic similarity."
        )

    else:

        explanation.append(
            "Geographic coordinates are unavailable or too distant."
        )

    # --------------------------------------------------------
    # Final recommendation
    # --------------------------------------------------------

    if result == "Strong Match":

        explanation.append(
            "Recommendation: The record pair can be treated "
            "as a high-confidence match."
        )

    elif result == "Possible Match":

        explanation.append(
            "Recommendation: Review the record manually "
            "before confirming the match."
        )

    else:

        explanation.append(
            "Recommendation: Do not automatically merge "
            "these records."
        )

    return " ".join(
        explanation
    )


# ============================================================
# DASHBOARD STATISTICS
# ============================================================

def calculate_statistics(matches):

    if matches.empty:

        return {
            "total": 0,
            "strong": 0,
            "possible": 0,
            "unreliable": 0,
            "average_score": 0
        }

    total = len(
        matches
    )

    strong = len(
        matches[
            matches[
                "ML Prediction"
            ]
            == "Strong Match"
        ]
    )

    possible = len(
        matches[
            matches[
                "ML Prediction"
            ]
            == "Possible Match"
        ]
    )

    unreliable = len(
        matches[
            matches[
                "ML Prediction"
            ]
            == "No Reliable Match"
        ]
    )

    average_score = (
        matches[
            "Final Match Score (%)"
        ]
        .astype(float)
        .mean()
    )

    return {

        "total": total,

        "strong": strong,

        "possible": possible,

        "unreliable": unreliable,

        "average_score":
            round(
                average_score,
                2
            )
    }


# ============================================================
# GEOSPATIAL DATA PREPARATION
# ============================================================
# ============================================================
# PREPARE GEOGRAPHIC COORDINATES
# ============================================================

def prepare_coordinates(df):

    df = df.copy()

    # --------------------------------------------------------
    # Standard latitude names
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Coordinates found
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # GeoDataFrame geometry
    # --------------------------------------------------------

    if (
        isinstance(df, gpd.GeoDataFrame)
        and
        "geometry" in df.columns
    ):

        try:

            if df.crs is not None:

                df = df.to_crs(
                    epsg=4326
                )

            points = df.geometry.representative_point()

            df["latitude"] = points.y
            df["longitude"] = points.x

        except Exception:

            df["latitude"] = None
            df["longitude"] = None

        return df

    # --------------------------------------------------------
    # No coordinates available
    # --------------------------------------------------------

    df["latitude"] = None
    df["longitude"] = None

    return df
    # --------------------------------------------------------
    # Alternative coordinate names
    # --------------------------------------------------------

    lat_candidates = [
        "lat",
        "y"
    ]

    lon_candidates = [
        "lon",
        "lng",
        "x"
    ]

    lat_column = next(
        (
            c for c in lat_candidates
            if c in df.columns
        ),
        None
    )

    lon_column = next(
        (
            c for c in lon_candidates
            if c in df.columns
        ),
        None
    )

    if (
        lat_column
        and
        lon_column
    ):

        df["latitude"] = pd.to_numeric(
            df[lat_column],
            errors="coerce"
        )

        df["longitude"] = pd.to_numeric(
            df[lon_column],
            errors="coerce"
        )

    return df


# ============================================================
# EXPORT FUNCTION
# ============================================================

def create_export_file(matches):

    if matches.empty:

        return None

    return matches.to_csv(
        index=False
    ).encode(
        "utf-8"
    )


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

        # Load coordinate file
        file_name = coordinate_file.name

        if file_name.lower().endswith(".csv"):

            coordinates = pd.read_csv(
                coordinate_file
            )

        else:

            coordinates = pd.read_excel(
                coordinate_file
            )

        # Standardize column names
        coordinates = standardize_columns(
            coordinates
        )

        # Check required columns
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

        # Keep only required columns
        coordinates = coordinates[
            required
        ].copy()

        # Convert coordinates to numbers
        coordinates["latitude"] = pd.to_numeric(
            coordinates["latitude"],
            errors="coerce"
        )

        coordinates["longitude"] = pd.to_numeric(
            coordinates["longitude"],
            errors="coerce"
        )

        # Normalize parcel IDs before matching
        data["_parcel_key"] = (
            data["parcel_id"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace("-", "", regex=False)
        )

        coordinates["_parcel_key"] = (
            coordinates["parcel_id"]
            .astype(str)
            .str.strip()
            .str.upper()
            .str.replace("-", "", regex=False)
        )

        # Remove duplicate coordinate records
        coordinates = coordinates.drop_duplicates(
            subset="_parcel_key"
        )

        # Remove existing coordinates if present
        data = data.drop(
            columns=[
                "latitude",
                "longitude"
            ],
            errors="ignore"
        )

        # Merge coordinates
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

        # Remove temporary key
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
# CONFLICT & ANOMALY DETECTION
# ============================================================

def detect_conflicts(matches):

    conflicts = []

    if matches is None or matches.empty:
        return pd.DataFrame()

    for _, row in matches.iterrows():

        parcel_id = row.get(
            "Source 1 Parcel",
            "Unknown"
        )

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

        # ----------------------------------------------------
        # OWNER CONFLICT
        # ----------------------------------------------------
        
        # ----------------------------------------------------
            # SMART PARCEL ID CONFLICT
            # ----------------------------------------------------

            source_parcel = str(
                row.get("Source 1 Parcel", "")
            ).strip()

            target_parcel = str(
                row.get("Source 2 Parcel", "")
            ).strip()

            final_score_value = float(
                row.get("Final Match Score (%)", 0)
            )

            if (
                target_parcel
                not in [
                    "",
                    "—",
                    "None",
                    "No Reliable Match"
                ]
                and parcel_similarity_value < 50
                and final_score_value < 70
            ):

                conflicts.append({
                    "Parcel ID": source_parcel,
                    "Conflict Type": "Parcel ID Conflict",
                    "Severity": "Medium",
                    "Score": round(
                        100 - parcel_similarity_value,
                        2
                    ),
                    "Description":
                        "Parcel identifiers show a substantial "
                        "mismatch and other matching evidence "
                        "is also weak."
                })
        # ----------------------------------------------------
        # AREA CONFLICT
        # ----------------------------------------------------

        if (
            row.get("Source 2 Parcel", "No Reliable Match")
            != "No Reliable Match"
            and area_similarity_value < 90
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Area Conflict",
                "Severity": (
                    "High"
                    if area_similarity_value < 70
                    else "Medium"
                ),
                "Score": round(
                    100 - area_similarity_value,
                    2
                ),
                "Description":
                    "Recorded parcel areas differ significantly."
            })

        # ----------------------------------------------------
        # PARCEL ID CONFLICT
        # ----------------------------------------------------

        if (
            row.get("Source 2 Parcel", "—")
            not in ["—", None]
            and parcel_similarity_value < 80
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Parcel ID Conflict",
                "Severity": (
                    "High"
                    if parcel_similarity_value < 60
                    else "Medium"
                ),
                "Score": round(
                    100 - parcel_similarity_value,
                    2
                ),
                "Description":
                    "Parcel identifiers have low similarity."
            })

        # ----------------------------------------------------
        # GEOGRAPHIC CONFLICT
        # ----------------------------------------------------

        if (
            row.get("Source 2 Parcel", "No Reliable Match")
            != "No Reliable Match"
            and geographic_similarity < 50
        ):

            conflicts.append({
                "Parcel ID": parcel_id,
                "Conflict Type": "Geospatial Conflict",
                "Severity": "High",
                "Score": round(
                    100 - geographic_similarity,
                    2
                ),
                "Description":
                    "Matched parcels have weak geographic proximity."
            })

    return pd.DataFrame(
        conflicts
    )

    # ============================================================
# ANOMALY SCORE
# ============================================================

def calculate_anomaly_score(row):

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

    # Average consistency across available evidence
    consistency_score = (
        0.30 * owner_similarity
        +
        0.30 * area_similarity_value
        +
        0.20 * parcel_similarity_value
        +
        0.20 * geographic_similarity
    )

    anomaly_score = (
        100 - consistency_score
    )

    return round(
        max(
            0,
            min(
                100,
                anomaly_score
            )
        ),
        2
    )
# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(
    "🌍 Urban Land Record Harmonization"
)

st.write(
    "Automated integration and intelligent harmonization "
    "of multi-source geospatial land records using "
    "Machine Learning and geospatial intelligence."
)

st.info(
    "Data Integration → Schema Harmonization → "
    "Unit Harmonization → Feature Engineering → "
    "ML Parcel Matching → Geospatial Analysis → "
    "Conflict Detection"
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "⚙️ Project Pipeline"
)

st.sidebar.write(
    "1. Upload land records"
)

st.sidebar.write(
    "2. Harmonize schemas"
)

st.sidebar.write(
    "3. Convert areas to m²"
)

st.sidebar.write(
    "4. ML parcel matching"
)

st.sidebar.write(
    "5. Geospatial intelligence"
)

st.sidebar.write(
    "6. Conflict detection"
)

st.sidebar.write(
    "7. Analytics"
)

st.sidebar.write(
    "8. Export results"
)


# ============================================================
# FILE UPLOAD
# ============================================================

st.header(
    "📂 Upload Land Records"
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
        key="source1"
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
        key="source2"
    )
# ============================================================
# OPTIONAL COORDINATE FILES
# ============================================================

st.subheader(
    "📍 Optional Parcel Coordinates"
)

coord_col1, coord_col2 = st.columns(2)

with coord_col1:

    coordinates_file1 = st.file_uploader(
        "Source 1 Coordinates",
        type=["csv", "xlsx"],
        key="coordinates1"
    )

with coord_col2:

    coordinates_file2 = st.file_uploader(
        "Source 2 Coordinates",
        type=["csv", "xlsx"],
        key="coordinates2"
    )

# ============================================================
# PROCESS FILES
# ============================================================

if (
    source1_file is not None
    and
    source2_file is not None
):

    try:

        # ----------------------------------------------------
        # Load
        # ----------------------------------------------------

        source1 = load_file(
            source1_file
        )

        source2 = load_file(
            source2_file
        )

        # ----------------------------------------------------
        # Preprocess
        # ----------------------------------------------------

        source1 = preprocess_data(
            source1
        )

        source2 = preprocess_data(
            source2
        )

        # ----------------------------------------------------
        # Coordinates
        # ----------------------------------------------------

        source1 = prepare_coordinates(
            source1
        )

        source2 = prepare_coordinates(
            source2
        )

        # ----------------------------------------------------
# Attach uploaded parcel coordinates
# ----------------------------------------------------

        source1 = attach_parcel_coordinates(
            source1,
            coordinates_file1
        )

        source2 = attach_parcel_coordinates(
            source2,
            coordinates_file2
        )

        # ----------------------------------------------------
        # Store in session state
        # ----------------------------------------------------

        # ----------------------------------------------------
# Store processed data separately
# ----------------------------------------------------

        st.session_state[
           "processed_source1"
        ] = source1

        st.session_state[
           "processed_source2"
        ] = source2

        st.success(
            "Both datasets loaded and harmonized successfully."
        )

        # ====================================================
        # DATA PREVIEW
        # ====================================================

        st.header(
            "📋 Harmonized Data Preview"
        )

        preview_col1, preview_col2 = st.columns(2)

        with preview_col1:

            st.subheader(
                "Source 1"
            )

            st.dataframe(
                source1,
                use_container_width=True,
                hide_index=True
            )

        with preview_col2:

            st.subheader(
                "Source 2"
            )

            st.dataframe(
                source2,
                use_container_width=True,
                hide_index=True
            )

        # ====================================================
        # MATCH BUTTON
        # ====================================================

        st.header(
            "🔗 Intelligent Parcel Matching"
        )

        find_button = st.button(
            "🔍 Find Matching Parcels",
            type="primary",
            use_container_width=True
        )

        if find_button:

            with st.spinner(
                "Running local ML parcel matching..."
            ):

                matches = find_matches(
                    source1,
                    source2
                )

            st.session_state[
                "matches"
            ] = matches

            st.success(
                "Parcel matching completed successfully."
            )


    except Exception as error:

        st.error(
            "Unable to process sources: "
            + str(error)
        )


# ============================================================
# SHOW MATCHING RESULTS
# ============================================================

if (
    "matches" in st.session_state
):

    matches = st.session_state[
        "matches"
    ]

    st.header(
        "🧠 ML-Based Parcel Matching"
    )

    st.dataframe(
        matches,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # MATCHING SUMMARY
    # ========================================================

    stats = calculate_statistics(
        matches
    )

    st.subheader(
        "📊 ML Matching Summary"
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:

        st.metric(
            "Total Parcels",
            stats["total"]
        )

    with c2:

        st.metric(
            "Strong Matches",
            stats["strong"]
        )

    with c3:

        st.metric(
            "Possible Matches",
            stats["possible"]
        )

    with c4:

        st.metric(
            "No Reliable Match",
            stats["unreliable"]
        )

    st.metric(
        "Average Match Score",
        f'{stats["average_score"]}%'
    )


    # ========================================================
    # CONFLICT DETECTION
    # ========================================================

    st.header(
        "⚠️ Conflict & Anomaly Detection"
    )

    conflicts = detect_conflicts(
        matches
    )

    st.session_state[
        "conflicts"
    ] = conflicts

    if conflicts.empty:

        st.success(
            "No major conflicts detected."
        )

    else:

        st.warning(
            f"{len(conflicts)} potential conflict(s) detected."
        )

        st.dataframe(
            conflicts,
            use_container_width=True,
            hide_index=True
        )


    # ========================================================
    # LOCAL AI EXPLANATION
    # ========================================================

    st.header(
        "🤖 Local AI Match Explanation"
    )

    if not matches.empty:

        selected_index = st.selectbox(
            "Select a parcel to explain",
            range(
                len(matches)
            ),
            format_func=lambda x:
                str(
                    matches.iloc[x][
                        "Source 1 Parcel"
                    ]
                )
        )

        selected_row = matches.iloc[
            selected_index
        ]

        explanation = generate_local_explanation(
            selected_row
        )

        st.info(
            explanation
        )


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    st.header(
        "🧠 Machine Learning Model"
    )

    st.write(
        "Random Forest classifier with engineered "
        "features including owner similarity, area "
        "similarity, area difference, parcel ID "
        "similarity, exact owner relationship, "
        "strong parcel ID relationship, and geographic "
        "similarity."
    )

    st.caption(
        "The matching model runs locally. "
        "No external AI API is used."
    )

    # ============================================================
# GEOSPATIAL MAP
# ============================================================

if "matches" in st.session_state:

    matches = st.session_state["matches"]

    st.header("🗺️ Geospatial Parcel Map")

    source1 = st.session_state.get(
        "processed_source1",
        pd.DataFrame()
    )

    source2 = st.session_state.get(
        "processed_source2",
        pd.DataFrame()
    )

    map_frames = []

    # --------------------------------------------------------
    # Source 1 coordinates
    # --------------------------------------------------------

    if (
        not source1.empty
        and
        "latitude" in source1.columns
        and
        "longitude" in source1.columns
    ):

        s1_map = source1[
            [
                "latitude",
                "longitude"
            ]
        ].copy()

        s1_map = s1_map.dropna()

        if not s1_map.empty:

            map_frames.append(
                s1_map
            )

    # --------------------------------------------------------
    # Source 2 coordinates
    # --------------------------------------------------------

    if (
        not source2.empty
        and
        "latitude" in source2.columns
        and
        "longitude" in source2.columns
    ):

        s2_map = source2[
            [
                "latitude",
                "longitude"
            ]
        ].copy()

        s2_map = s2_map.dropna()

        if not s2_map.empty:

            map_frames.append(
                s2_map
            )

    # --------------------------------------------------------
    # Display map
    # --------------------------------------------------------

    if map_frames:

        map_data = pd.concat(
            map_frames,
            ignore_index=True
        )

        st.map(
            map_data,
            latitude="latitude",
            longitude="longitude",
            use_container_width=True
        )

    else:

        st.info(
            "No latitude/longitude coordinates are available "
            "for the uploaded datasets."
        )


# ============================================================
# ANALYTICS DASHBOARD
# ============================================================

if "matches" in st.session_state:

    matches = st.session_state[
        "matches"
    ]

    st.header(
        "📊 Analytics Dashboard"
    )

    if not matches.empty:

        # ----------------------------------------------------
        # Match distribution
        # ----------------------------------------------------

        chart_data = pd.DataFrame({

            "Match Type": [
                "Strong Match",
                "Possible Match",
                "No Reliable Match"
            ],

            "Count": [
                len(
                    matches[
                        matches[
                            "ML Prediction"
                        ]
                        == "Strong Match"
                    ]
                ),

                len(
                    matches[
                        matches[
                            "ML Prediction"
                        ]
                        == "Possible Match"
                    ]
                ),

                len(
                    matches[
                        matches[
                            "ML Prediction"
                        ]
                        == "No Reliable Match"
                    ]
                )
            ]
        })

        st.subheader(
            "Match Distribution"
        )

        st.bar_chart(
            chart_data.set_index(
                "Match Type"
            )
        )

        # ----------------------------------------------------
        # Similarity comparison
        # ----------------------------------------------------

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

            st.subheader(
                "Similarity Analysis"
            )

            average_similarity = (
                matches[
                    available_columns
                ]
                .astype(float)
                .mean()
                .round(2)
            )

            st.bar_chart(
                average_similarity
            )

        # ----------------------------------------------------
        # Match score distribution
        # ----------------------------------------------------

        if "Final Match Score (%)" in matches.columns:

            st.subheader(
                "Final Match Score"
            )

            score_data = matches[
                [
                    "Source 1 Parcel",
                    "Final Match Score (%)"
                ]
            ].copy()

            score_data = score_data.set_index(
                "Source 1 Parcel"
            )

            st.bar_chart(
                score_data
            )


# ============================================================
# CONFLICT ANALYTICS
# ============================================================

if "conflicts" in st.session_state:

    conflicts = st.session_state[
        "conflicts"
    ]

    st.header(
        "⚠️ Conflict Analytics"
    )

    if conflicts.empty:

        st.success(
            "No conflicts detected."
        )

    else:

        conflict_count = (
            conflicts[
                "Conflict Type"
            ]
            .value_counts()
        )

        st.bar_chart(
            conflict_count
        )


# ============================================================
# LOCAL AI EXPLANATION SUMMARY
# ============================================================

if "matches" in st.session_state:

    matches = st.session_state[
        "matches"
    ]

    st.header(
        "🤖 Intelligent Harmonization Summary"
    )

    if not matches.empty:

        strong_count = len(
            matches[
                matches[
                    "ML Prediction"
                ]
                == "Strong Match"
            ]
        )

        possible_count = len(
            matches[
                matches[
                    "ML Prediction"
                ]
                == "Possible Match"
            ]
        )

        unreliable_count = len(
            matches[
                matches[
                    "ML Prediction"
                ]
                == "No Reliable Match"
            ]
        )

        total_count = len(
            matches
        )

        st.write(
            f"The system analyzed **{total_count} parcel record(s)**. "
            f"It identified **{strong_count} strong match(es)**, "
            f"**{possible_count} possible match(es)** and "
            f"**{unreliable_count} record(s)** requiring "
            f"additional verification."
        )

        if unreliable_count > 0:

            st.warning(
                "Some records should be manually verified "
                "before being merged into the final land database."
            )

        else:

            st.success(
                "All processed records received a reliable "
                "candidate match."
            )


# ============================================================
# EXPORT RESULTS
# ============================================================

if "matches" in st.session_state:

    matches = st.session_state[
        "matches"
    ]

    st.header(
        "📥 Export Harmonized Results"
    )

    if not matches.empty:

        csv_data = create_export_file(
            matches
        )

        st.download_button(
            label="⬇️ Download Harmonized CSV",
            data=csv_data,
            file_name="harmonized_parcel_matches.csv",
            mime="text/csv",
            use_container_width=True
        )

        # ----------------------------------------------------
        # Conflict export
        # ----------------------------------------------------

        if (
            "conflicts"
            in st.session_state
        ):

            conflicts = st.session_state[
                "conflicts"
            ]

            if not conflicts.empty:

                conflict_csv = conflicts.to_csv(
                    index=False
                ).encode(
                    "utf-8"
                )

                st.download_button(
                    label="⬇️ Download Conflict Report",
                    data=conflict_csv,
                    file_name="parcel_conflict_report.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ============================================================
# PROJECT FOOTER
# ============================================================

st.divider()

st.caption(
    "🌍 Urban Land Record Harmonization | "
    "Machine Learning + Geospatial Intelligence | "
    "Local Processing | No External AI API"
)