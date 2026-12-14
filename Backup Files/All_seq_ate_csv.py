import os
import glob
import re
import pandas as pd


# ============================================================
# FOLDER PATHS
# ============================================================

WITH_VEG_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc"
WITHOUT_VEG_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc_suppressed"

OUTPUT_FILE = "All_sequences_RTE.csv"


# ============================================================
# FUNCTION TO EXTRACT ATE FROM TXT FILES
# ============================================================

def read_ate_results(folder, condition):

    files = sorted(glob.glob(os.path.join(folder, "*.txt")))

    results = []

    for file in files:

        filename = os.path.basename(file)

        # Extract sequence number from filename
        # Example:
        # res-seq-00_vc-100cm.txt
        #              ^^
        match = re.search(r"seq-(\d+)", filename)

        if match is None:
            print(f"Skipping: {filename}")
            continue

        sequence = match.group(1).zfill(2)

        # Read file
        with open(file, "r") as f:
            text = f.read()

        # Find absolute trajectory error
        match_rte = re.search(
            r"sequence_error:\s*\(([^,]+),\s*([^)]+)\)",
            text
        )

        if match_rte is None:
            print(f"RTE not found in: {filename}")
            continue

        translational_rte = float(match_rte.group(1))
        rotational_rte = float(match_rte.group(2))
	
        results.append({
            "Sequence": sequence,
            condition: rotational_rte
        })

        print(
            f"Seq {sequence}: "
            f"RTE = {rotational_rte:.6f} deg/m"
        )

    return pd.DataFrame(results)


# ============================================================
# READ BOTH CONDITIONS
# ============================================================

with_veg = read_ate_results(
    WITH_VEG_FOLDER,
    "With_Vegetation"
)

without_veg = read_ate_results(
    WITHOUT_VEG_FOLDER,
    "Without_Vegetation"
)


# ============================================================
# COMBINE
# ============================================================

combined = pd.merge(
    with_veg,
    without_veg,
    on="Sequence",
    how="outer"
)

combined = combined.sort_values("Sequence")


# ============================================================
# SAVE CSV
# ============================================================

combined.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n======================================")
print("Combined ATE results")
print("======================================")
print(combined)

print(f"\nSaved to: {OUTPUT_FILE}")


