import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# INPUT
# ============================================================
CSV_FILE = "All_sequences_RTE.csv"

# ============================================================
# READ DATA
# ============================================================
df = pd.read_csv(CSV_FILE)

df["Sequence"] = df["Sequence"].astype(str).str.zfill(2)
df = df.sort_values("Sequence")

x = np.arange(len(df))

with_veg = df["With_Vegetation"].values
without_veg = df["Without_Vegetation"].values

# ============================================================
# PLOT
# ============================================================
fig, ax = plt.subplots(figsize=(12, 7))

# With vegetation
ax.plot(
    x,
    with_veg,
    marker="o",
    markersize=7,
    linewidth=2,
    label="With vegetation"
)

# Without vegetation
ax.plot(
    x,
    without_veg,
    marker="o",
    markersize=7,
    linewidth=2,
    label="Without vegetation"
)

# ============================================================
# NORMAL LINEAR Y-AXIS
# ============================================================
max_value = max(
    with_veg.max(),
    without_veg.max()
)

# Add a little space above the highest value
y_max = np.ceil(max_value / 0.05) * 0.05

ax.set_ylim(0, y_max)

# Tick every 0.05
ax.set_yticks(
    np.arange(0, y_max + 0.001, 0.05)
)

# ============================================================
# X AXIS
# ============================================================
ax.set_xticks(x)
ax.set_xticklabels(df["Sequence"])

# ============================================================
# LABELS
# ============================================================
ax.set_xlabel("Sequence")
ax.set_ylabel("RTE (deg/m)")

ax.set_title(
    "Relative Trajectory Error — With vs Without Vegetation"
)

# ============================================================
# GRID
# ============================================================
ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

# ============================================================
# LEGEND
# ============================================================
ax.legend()

# ============================================================
# SAVE
# ============================================================
plt.tight_layout()

plt.savefig(
    "RTE_with_vs_without_vegetation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
