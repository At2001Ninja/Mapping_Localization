import pandas as pd

BASE_DIR = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/KITTI Seq Frames Percentage Vegetation/"

files = [
    BASE_DIR + "sequence00_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence01_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence02_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence03_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence04_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence05_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence06_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence07_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence08_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence09_frame_vegetation_percentage.csv",
    BASE_DIR + "sequence10_frame_vegetation_percentage.csv"
]

results = []

for file in files:

    df = pd.read_csv(file)

    urban = (df["Environment"] == "Urban").sum()
    rural = (df["Environment"] == "Rural").sum()

    total = urban + rural

    urban_percent = urban / total * 100
    rural_percent = rural / total * 100

    final_environment = "Urban" if urban > rural else "Rural"

    sequence = file[8:10]

    results.append([
        sequence,
        total,
        urban,
        rural,
        round(urban_percent, 2),
        round(rural_percent, 2),
        final_environment
    ])

summary = pd.DataFrame(
    results,
    columns=[
        "Sequence",
        "Total Frames",
        "Urban Frames",
        "Rural Frames",
        "Urban %",
        "Rural %",
        "Final Environment"
    ]
)

summary.to_excel(
    "sequence_environment_summary.xlsx",
    index=False
)

print("\nSequence Environment Summary")
print(summary)
print("\nSaved: sequence_environment_summary.xlsx")
