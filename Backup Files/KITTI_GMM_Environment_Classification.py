#!/usr/bin/env python3
"""KITTI Urban/Rural classification using GMM and three segment features."""

from pathlib import Path
import re
import sys

import cv2
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# ------------------------- PATHS ------------------------------------
DATASET_ROOT = Path("/home/hs-coburg.de/nir6645s/dataset/data_odometry_color/dataset")
FEATURE_EXCEL = Path("/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/All_Sequences_Building_Vegetation.xlsx")
OUTPUT_DIR = Path("/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/KITTI_Env_Results")
OUTPUT_EXCEL = OUTPUT_DIR / "KITTI_GMM_Environment_Classification.xlsx"
OUTPUT_CSV = OUTPUT_DIR / "KITTI_GMM_Environment_Classification.csv"

# --------------------- IMAGE SETTINGS -------------------------------
IMAGE_FOLDER = "image_2"       # Change to image_3 only if that is your camera folder
IMAGE_SAMPLE_STEP = 10         # One image every 10 frames
GREEN_LOWER = np.array([25, 35, 25], dtype=np.uint8)   # HSV
GREEN_UPPER = np.array([95, 255, 255], dtype=np.uint8)


def find_column(df, candidates):
    normalized = {
        str(c).strip().lower().replace(" ", "").replace("_", ""): c
        for c in df.columns
    }
    for candidate in candidates:
        key = candidate.strip().lower().replace(" ", "").replace("_", "")
        if key in normalized:
            return normalized[key]
    for candidate in candidates:
        key = candidate.strip().lower().replace(" ", "").replace("_", "")
        for name, original in normalized.items():
            if key in name:
                return original
    raise KeyError(f"Missing columns {candidates}. Available: {list(df.columns)}")


def parse_segment(value):
    nums = re.findall(r"\d+", str(value))
    if len(nums) < 2:
        raise ValueError(f"Cannot parse frame segment: {value}")
    return int(nums[0]), int(nums[1])


def green_percentage(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    return 100.0 * np.count_nonzero(mask) / mask.size


def get_sequence(sheet_name):
    match = re.search(r"(\d{2})", str(sheet_name))
    if not match:
        raise ValueError(f"Cannot identify sequence from sheet {sheet_name}")
    return match.group(1)


def load_features():
    if not FEATURE_EXCEL.exists():
        raise FileNotFoundError(f"Feature workbook not found: {FEATURE_EXCEL}")

    workbook = pd.ExcelFile(FEATURE_EXCEL)
    rows = []

    for sheet in workbook.sheet_names:
        seq = get_sequence(sheet)
        print(f"\nProcessing sequence {seq}...")
        source = pd.read_excel(FEATURE_EXCEL, sheet_name=sheet)

        segment_col = find_column(source, ["Frame Segment", "segment"])
        vegetation_col = find_column(source, ["Vegetation %", "vegetation_percent", "vegetation_pct", "veg_pct"])
        building_col = find_column(source, ["Building %", "building_percent", "building_pct"])

        image_dir = DATASET_ROOT / "sequences" / seq / IMAGE_FOLDER
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Camera image folder not found: {image_dir}")

        for _, item in source.iterrows():
            start, end = parse_segment(item[segment_col])
            green_values = []

            for frame in range(start, end + 1, IMAGE_SAMPLE_STEP):
                image_path = image_dir / f"{frame:06d}.png"
                if image_path.is_file():
                    value = green_percentage(image_path)
                    if value is not None:
                        green_values.append(value)

            rows.append({
                "sequence": seq,
                "segment": str(item[segment_col]),
                "start_frame": start,
                "end_frame": end,
                "building_percent": float(item[building_col]),
                "vegetation_percent": float(item[vegetation_col]),
                "image_green_percent": float(np.mean(green_values)) if green_values else np.nan,
                "images_used": len(green_values),
                "image_status": "OK" if green_values else "No images found",
            })

        print(f"  Segments: {len(source)}")

    df = pd.DataFrame(rows)
    required = ["building_percent", "vegetation_percent", "image_green_percent"]
    missing = df[required].isna().any(axis=1)

    if missing.any():
        details = df.loc[missing, ["sequence", "segment", "image_status"]]
        raise ValueError(
            "Missing feature values found. Check camera image paths. "
            "No rows have been silently dropped:\n" + details.to_string(index=False)
        )

    return df


def run_gmm(df):
    features = ["building_percent", "vegetation_percent", "image_green_percent"]
    X = df[features].to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    df["building_percent_scaled"] = X_scaled[:, 0]
    df["vegetation_percent_scaled"] = X_scaled[:, 1]
    df["image_green_percent_scaled"] = X_scaled[:, 2]

    model = GaussianMixture(
        n_components=2,
        covariance_type="full",
        n_init=10,
        max_iter=300,
        reg_covar=1e-5,
        random_state=42,
    )
    clusters = model.fit_predict(X_scaled)

    # Label the component with the higher mean standardized building feature Urban.
    building_means = [
        X_scaled[clusters == k, 0].mean() if np.any(clusters == k) else -np.inf
        for k in range(2)
    ]
    urban_cluster = int(np.argmax(building_means))

    probabilities = model.predict_proba(X_scaled)
    df["gmm_cluster"] = clusters
    df["environment"] = np.where(clusters == urban_cluster, "Urban", "Rural")
    df["classification_probability"] = probabilities[np.arange(len(df)), clusters]

    print("\nGMM converged:", model.converged_)
    print("GMM iterations:", model.n_iter_)
    print("\nClassification counts across all sequences:")
    print(df["environment"].value_counts().to_string())

    counts = (
        df.groupby(["sequence", "environment"]).size()
        .unstack(fill_value=0)
        .reindex(columns=["Rural", "Urban"], fill_value=0)
        .sort_index()
    )
    print("\nPer-sequence Urban/Rural counts:")
    print(counts.to_string())
    return df


def save_results(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = (
        df.groupby("environment")
        .agg(
            number_of_segments=("segment", "count"),
            mean_building_percent=("building_percent", "mean"),
            mean_vegetation_percent=("vegetation_percent", "mean"),
            mean_image_green_percent=("image_green_percent", "mean"),
            mean_classification_probability=("classification_probability", "mean"),
        )
        .reset_index()
    )

    counts = (
        df.groupby(["sequence", "environment"]).size()
        .unstack(fill_value=0)
        .reindex(columns=["Rural", "Urban"], fill_value=0)
        .reset_index()
    )

    with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Segment_Classification", index=False)
        summary.to_excel(writer, sheet_name="Environment_Summary", index=False)
        counts.to_excel(writer, sheet_name="Per_Sequence_Counts", index=False)

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nExcel saved: {OUTPUT_EXCEL}")
    print(f"CSV saved: {OUTPUT_CSV}")


def main():
    print("Starting KITTI GMM environment classification...")
    print("Pose error is not used for environment classification.")
    data = load_features()
    data = run_gmm(data)
    save_results(data)
    print("\nClassification completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise
