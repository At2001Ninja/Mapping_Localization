
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# KITTI Odometry ground-truth poses
POSE_DIR = Path(
    "/home/hs-coburg.de/nir6645s/dataset/dataset/poses"
)

OUTPUT_DIR = Path("./all_sequence_segment_mapping")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEGMENT_SIZE = 100

for seq_num in range(11):
    seq = f"{seq_num:02d}"
    pose_file = POSE_DIR / f"{seq}.txt"

    if not pose_file.exists():
        print(f"Sequence {seq}: pose file not found. Skipping.")
        continue

    # Load ground-truth poses
    poses = np.loadtxt(pose_file).reshape(-1, 3, 4)
    positions = poses[:, :, 3]

    x = positions[:, 0]
    z = positions[:, 2]

    rows = []

    # Create segment positions
    for start in range(0, len(poses), SEGMENT_SIZE):
        end = min(start + SEGMENT_SIZE - 1, len(poses) - 1)
        mid = (start + end) // 2

        rows.append({
            "Sequence": seq,
            "Frame Segment": f"{start}-{end}",
            "Start Frame": start,
            "Mid Frame": mid,
            "End Frame": end,
            "Start X (m)": x[start],
            "Start Z (m)": z[start],
            "Mid X (m)": x[mid],
            "Mid Z (m)": z[mid],
            "End X (m)": x[end],
            "End Z (m)": z[end],
        })

    df = pd.DataFrame(rows)

    # Save a CSV for this sequence
    csv_path = OUTPUT_DIR / f"sequence_{seq}_segment_positions.csv"
    df.to_csv(csv_path, index=False)

    # Plot the trajectory
    fig, ax = plt.subplots(figsize=(14, 10))

    ax.plot(x, z, linewidth=1.2, label="Ground-truth trajectory")
    ax.scatter(x[::SEGMENT_SIZE], z[::SEGMENT_SIZE], s=12)

    # Label each segment at its midpoint
    for _, row in df.iterrows():
        ax.annotate(
            row["Frame Segment"],
            (row["Mid X (m)"], row["Mid Z (m)"]),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points"
        )

    ax.set_xlabel("KITTI X position (m)")
    ax.set_ylabel("KITTI Z position (m)")
    ax.set_title(
        f"KITTI Sequence {seq} — 100-Frame Segments"
    )
    ax.axis("equal")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()

    plot_path = OUTPUT_DIR / f"sequence_{seq}_trajectory.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        f"Sequence {seq}: {len(poses)} frames, "
        f"{len(df)} segments"
    )

print(f"\nAll outputs saved to:\n{OUTPUT_DIR.resolve()}")
