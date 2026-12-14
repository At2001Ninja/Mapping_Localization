import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# INPUT
# ============================================================
CSV_FILE = "all_sequences_ATE.csv"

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
# NONLINEAR Y AXIS
# ============================================================
ax.set_yscale(
    "symlog",
    linthresh=10,
    linscale=1.5
)

# Keep useful readable ticks
ax.set_yticks([
    0,
    10,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    200,
    300,
    400
])

ax.set_yticklabels([
    "0",
    "10",
    "20",
    "30",
    "40",
    "50",
    "60",
    "70",
    "80",
    "90",
    "100",
    "200",
    "300",
    "400"
])

# ============================================================
# X AXIS
# ============================================================
ax.set_xticks(x)
ax.set_xticklabels(df["Sequence"])

# ============================================================
# LABELS
# ============================================================
ax.set_xlabel("Sequence")
ax.set_ylabel("ATE (m)")

ax.set_title(
    "Absolute Trajectory Error — With vs Without Vegetation"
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
    "ATE_with_vs_without_vegetation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
