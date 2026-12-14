#!/usr/bin/env python3
"""
FINAL KITTI segment environment classification (100-frame segments)

Method:
  - Transparent rule-based urbanicity score from LiDAR building %, LiDAR
    vegetation %, and camera-image green-pixel %.
  - Otsu's thresholding (established histogram threshold method) separates
    the score into two data-driven groups: Urban and Rural.
  - Pose error is NOT used to assign environment labels. It is analysed only
    after classification to avoid circular reasoning.

Expected Excel columns (names may contain spaces/underscores):
  Sequence | Segment (e.g. 0-99) | Building_Per | Veg_Per | Pose_Error
Pose_Error is optional. Each row must represent one segment.
Workbook may contain one sheet or multiple sequence sheets. If Sequence is
absent, sheet names must contain the sequence number (e.g. Seq00).

KITTI colour image layout:
  DATASET_ROOT/sequences/00/image_2/000000.png
(or image_3; the script checks both).

Install:
  pip install numpy pandas openpyxl opencv-python scipy

Edit the three paths in CONFIG, then run this file once.
"""

from pathlib import Path
import re
import cv2
import numpy as np
import pandas as pd

# ------------------------------- CONFIG ------------------------------------
DATASET_ROOT = Path("/home/hs-coburg.de/nir6645s/dataset/data_odometry_color/dataset")
EXCEL_FILE = Path("/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/All_Sequences_Building_Vegetation.xlsx")
OUTPUT_DIR = Path("/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/KITTI_Env_Results")
# ---------------------------------------------------------------------------
SEGMENT_SIZE = 100
N_IMAGES_PER_SEGMENT = 10


def clean(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def column(df, names):
    cols = {clean(c): c for c in df.columns}
    for n in names:
        if clean(n) in cols:
            return cols[clean(n)]
    for c in df.columns:
        if any(clean(n) in clean(c) for n in names):
            return c
    return None


def get_seq(sheet_name, row, seq_col):
    if seq_col is not None and pd.notna(row[seq_col]):
        m = re.search(r"\d+", str(row[seq_col]))
        if m:
            return f"{int(m.group()):02d}"
    m = re.search(r"\d+", str(sheet_name))
    if m:
        return f"{int(m.group()):02d}"
    raise ValueError(f"Cannot identify sequence in sheet '{sheet_name}'.")


def get_segment(row, seg_col, start_col, end_col):
    if start_col and end_col and pd.notna(row[start_col]) and pd.notna(row[end_col]):
        return int(row[start_col]), int(row[end_col])
    if seg_col is None or pd.isna(row[seg_col]):
        return None
    nums = re.findall(r"\d+", str(row[seg_col]))
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    if len(nums) == 1:
        start = int(nums[0])
        return start, start + SEGMENT_SIZE - 1
    return None


def load_excel():
    if not EXCEL_FILE.exists():
        raise FileNotFoundError(f"Excel file not found: {EXCEL_FILE}")
    sheets = pd.read_excel(EXCEL_FILE, sheet_name=None)
    records = []
    for sheet, df in sheets.items():
        if df.empty:
            continue
        b = column(df, ["building", "building_per", "building_percentage", "building_percent", "building_pct"])
        v = column(df, ["vegetation", "veg", "vegetation_per", "vegetation_percentage", "vegetation_percent", "veg_pct"])
        s = column(df, ["segment", "frame_segment", "frame_range", "frames"])
        st = column(df, ["start_frame", "frame_start"])
        en = column(df, ["end_frame", "frame_end"])
        q = column(df, ["sequence", "seq", "sequence_id"])
        p = column(df, ["pose_error", "position_error", "translation_error", "sum_pose_error"])
        if b is None or v is None or (s is None and not (st and en)):
            continue
        for _, row in df.iterrows():
            seg = get_segment(row, s, st, en)
            if seg is None:
                continue
            bv = pd.to_numeric(row[b], errors="coerce")
            vv = pd.to_numeric(row[v], errors="coerce")
            if pd.isna(bv) or pd.isna(vv):
                continue
            records.append({
                "sequence": get_seq(sheet, row, q),
                "start_frame": seg[0], "end_frame": seg[1],
                "segment": f"{seg[0]}-{seg[1]}",
                "building_percent": float(bv),
                "vegetation_percent": float(vv),
                "pose_error": pd.to_numeric(row[p], errors="coerce") if p else np.nan
            })
    if not records:
        raise ValueError(
            "No segment rows found. Required columns: segment/frame range, "
            "building percentage and vegetation percentage. Add a Sequence "
            "column or name sheets Seq00...Seq10."
        )
    return pd.DataFrame(records).drop_duplicates(
        ["sequence", "start_frame", "end_frame"]
    ).sort_values(["sequence", "start_frame"]).reset_index(drop=True)


def sequence_image_folder(seq):
    root = DATASET_ROOT / "sequences" / seq
    for sub in ("image_2", "image_3"):
        p = root / sub
        if p.is_dir():
            return p
    raise FileNotFoundError(f"No image_2/image_3 folder for sequence {seq}: {root}")


def camera_green_percent(seq, start, end):
    folder = sequence_image_folder(seq)
    frame_ids = np.linspace(start, end, min(N_IMAGES_PER_SEGMENT, end-start+1))
    frame_ids = sorted(set(int(round(x)) for x in frame_ids))
    ratios = []
    for frame in frame_ids:
        f = folder / f"{frame:06d}.png"
        if not f.exists():
            f = folder / f"{frame:06d}.jpg"
        if not f.exists():
            continue
        im = cv2.imread(str(f))
        if im is None:
            continue
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        # Broad HSV green mask. Used as a supporting visual vegetation cue.
        green = (
            (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 95) &
            (hsv[:, :, 1] >= 35) & (hsv[:, :, 2] >= 25)
        )
        ratios.append(100.0 * float(green.mean()))
    return (float(np.mean(ratios)), len(ratios)) if ratios else (np.nan, 0)


def otsu_threshold(values, bins=256):
    """Otsu between-class variance threshold for one-dimensional values."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.ptp(x) == 0:
        return float(np.median(x)) if len(x) else 0.0
    hist, edges = np.histogram(x, bins=bins)
    hist = hist.astype(float)
    prob = hist / hist.sum()
    centres = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centres)
    total_mu = mu[-1]
    denom = omega * (1.0 - omega)
    between = np.zeros_like(denom)
    valid = denom > 0
    between[valid] = (total_mu * omega[valid] - mu[valid]) ** 2 / denom[valid]
    idx = int(np.argmax(between))
    return float(centres[idx])


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_excel()
    sequences = sorted(df["sequence"].unique(), key=lambda x: int(x))
    print(f"Loaded {len(df)} segment rows across {len(sequences)} sequences.")

    # Process one sequence at a time: Seq00, Seq01, ...
    # Keep the extracted segment features together so one common Otsu threshold
    # can be applied to all sequences for a consistent Urban/Rural definition.
    processed_parts = []
    for seq in sequences:
        seq_df = df[df["sequence"] == seq].copy()
        print(f"\nProcessing Seq{seq}: {len(seq_df)} segments")

        green_vals, image_counts = [], []
        for _, r in seq_df.iterrows():
            g, n = camera_green_percent(
                seq, int(r["start_frame"]), int(r["end_frame"])
            )
            green_vals.append(g)
            image_counts.append(n)

        seq_df["image_green_percent"] = green_vals
        seq_df["images_used"] = image_counts

        missing_image = seq_df["image_green_percent"].isna()
        seq_df.loc[missing_image, "image_green_percent"] = seq_df.loc[
            missing_image, "vegetation_percent"
        ]
        seq_df["image_status"] = np.where(
            missing_image,
            "Image unavailable; LiDAR vegetation used as proxy",
            "Camera images analysed"
        )
        processed_parts.append(seq_df)
        print(f"Finished Seq{seq}: image features extracted.")

    # Combine the sequentially processed sequences, then apply a single
    # dataset-wide score scaling and Otsu threshold for consistent labels.
    df = pd.concat(processed_parts, ignore_index=True)

    features = ["building_percent", "vegetation_percent", "image_green_percent"]
    for c in features:
        lo, hi = df[c].min(), df[c].max()
        df[c + "_scaled"] = 0.0 if hi == lo else (df[c] - lo) / (hi - lo)

    df["urbanicity_score"] = (
        df["building_percent_scaled"]
        - 0.5 * df["vegetation_percent_scaled"]
        - 0.5 * df["image_green_percent_scaled"]
    )

    threshold = otsu_threshold(df["urbanicity_score"].values)
    df["environment"] = np.where(
        df["urbanicity_score"] >= threshold, "Urban", "Rural"
    )
    df["otsu_urbanicity_threshold"] = threshold


    summary = df.groupby("environment").agg(
        number_of_segments=("segment", "count"),
        mean_building_percent=("building_percent", "mean"),
        mean_vegetation_percent=("vegetation_percent", "mean"),
        mean_image_green_percent=("image_green_percent", "mean"),
    ).reset_index()

    # Also include a per-sequence count table for checking each sequence.
    sequence_summary = df.pivot_table(
        index="sequence", columns="environment", values="segment",
        aggfunc="count", fill_value=0
    ).reset_index()

    output = OUTPUT_DIR / "KITTI_Final_Environment_Classification.xlsx"
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Segment_Classification", index=False)
        summary.to_excel(writer, sheet_name="Environment_Summary", index=False)
        sequence_summary.to_excel(writer, sheet_name="Per_Sequence_Counts", index=False)
        
    df.to_csv(OUTPUT_DIR / "KITTI_Final_Environment_Classification.csv", index=False)

    print("\nClassification counts across all sequences:")
    print(df["environment"].value_counts().to_string())
    print("\nPer-sequence Urban/Rural counts:")
    print(sequence_summary.to_string(index=False))
    print(f"\nCommon Otsu threshold: {threshold:.6f}")
    print(f"Excel saved: {output}")
    print(f"CSV saved: {OUTPUT_DIR / 'KITTI_Final_Environment_Classification.csv'}")
    print("\nPose error was not used to assign environment labels; it is analysed separately.")


if __name__ == "__main__":
    main()
