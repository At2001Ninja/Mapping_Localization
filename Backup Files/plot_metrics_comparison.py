import os
import re
import matplotlib.pyplot as plt

WITH_VEG_FOLDER = "./results_semanitc/"
WITHOUT_VEG_FOLDER = "./results_semanitc_suppressed/"

SEQUENCES = [f"{i:02d}" for i in range(11)]


def read_metrics(folder, seq):
    filename = next(
        (f for f in os.listdir(folder)
         if f.startswith(f"res_seq-{seq}_") and f.endswith(".txt")),
        None
    )

    if filename is None:
        raise FileNotFoundError(f"Missing result for Seq {seq} in {folder}")

    with open(os.path.join(folder, filename)) as f:
        text = f.read()

    ate = re.search(
        r"absolute_trajectory_error:\s*\(([^,]+),\s*([^)]+)\)", text
    )
    rte = re.search(
        r"sequence_error:\s*\(([^,]+),\s*([^)]+)\)", text
    )

    if not ate or not rte:
        raise ValueError(f"Could not read ATE/RTE values from {filename}")

    return {
        "rot_ate": float(ate.group(1)),
        "trans_ate": float(ate.group(2)),
        "trans_rte": float(rte.group(1)),
        "rot_rte": float(rte.group(2))
    }


with_veg = [read_metrics(WITH_VEG_FOLDER, s) for s in SEQUENCES]
without_veg = [read_metrics(WITHOUT_VEG_FOLDER, s) for s in SEQUENCES]


# PLOT 1: Both ATE metrics
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

for axis, key, ylabel, title in [
    (ax[0], "rot_ate", "Rotational ATE (rad)", "Rotational ATE"),
    (ax[1], "trans_ate", "Translational ATE (m)", "Translational ATE")
]:
    axis.plot(SEQUENCES, [x[key] for x in with_veg], "o-", label="With vegetation")
    axis.plot(SEQUENCES, [x[key] for x in without_veg], "o-", label="Without vegetation")
    axis.set_xlabel("Sequence")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()

fig.suptitle("ATE: With vs Without Vegetation")
fig.tight_layout()
fig.savefig("ATE_comparison.png", dpi=300, bbox_inches="tight")


# PLOT 2: Both RTE / sequence-error metrics
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

for axis, key, ylabel, title in [
    (ax[0], "trans_rte", "Relative translational error (%)",
     "Relative Translational Error"),
    (ax[1], "rot_rte", "Relative rotational error (deg/m)",
     "Relative Rotational Error")
]:
    axis.plot(SEQUENCES, [x[key] for x in with_veg], "o-", label="With vegetation")
    axis.plot(SEQUENCES, [x[key] for x in without_veg], "o-", label="Without vegetation")
    axis.set_xlabel("Sequence")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.grid(True, linestyle="--", alpha=0.4)
    axis.legend()

fig.suptitle("RTE: With vs Without Vegetation")
fig.tight_layout()
fig.savefig("RTE_comparison.png", dpi=300, bbox_inches="tight")

plt.show()

print("Saved: ATE_comparison.png")
print("Saved: RTE_comparison.png")
