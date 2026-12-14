import os
import pandas as pd
import numpy as np

INPUT_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semantic_suppressed"

OUTPUT_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/Extracted Poses Suppressed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

voxel_size = {
    "00": "100cm",
    "01": "50cm",
    "02": "100cm",
    "03": "100cm",
    "04": "100cm",
    "05": "100cm",
    "06": "100cm",
    "07": "100cm",
    "08": "100cm",
    "09": "100cm",
    "10": "100cm"
}

for seq in ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]:

    input_file = os.path.join(
        INPUT_FOLDER, f"res_seq-{seq}_vc-{voxel_size[seq]}.csv"
    )

    output_file = os.path.join(
        OUTPUT_FOLDER, f"poses_seq_{seq}.txt"
    )

    df = pd.read_csv(input_file)

    with open(output_file, "w") as f:

        for value in df["pose"]:

            values = np.fromstring(
                value.replace("[", " ").replace("]", " "),
                sep=" "
            )

            if len(values) == 16:
                T = values.reshape(4, 4)

            elif len(values) == 12:
                T = np.eye(4)
                T[:3, :4] = values.reshape(3, 4)

            else:
                raise ValueError(
                    f"Unexpected pose size in sequence {seq}: {len(values)}"
                )

            # Save KITTI-style 3x4 pose
            np.savetxt(f, T[:3, :4].reshape(1, 12), fmt="%.9f")

    print(f"Sequence {seq}: Saved {len(df)} poses -> {output_file}")

print("\nAll selected suppressed sequences extracted successfully.")
