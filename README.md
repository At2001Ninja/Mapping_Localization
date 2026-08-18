<<<<<<< HEAD
# Semantic Mapping & Localization Example (KITTI Dataset)

This repository provides an example workflow for creating semantic maps from the KITTI dataset and performing localization using KISS-ICP. The workflow includes:

- **Semantic Map Creation:** Extracting and filtering semantic labels from KITTI LiDAR data, transforming them into a global map.
- **Localization:** Using KISS-ICP to localize new scans within the precomputed semantic map.
- **Visualization:** Visualizing both the mapping and localization process using Open3D.

---

## Project Structure

- `main_create_semanitc_maps.py`: Script to generate semantic point cloud maps from KITTI odometry sequences.
- `main_localization_kiss-icp.py`: Script to perform localization using KISS-ICP on the generated semantic maps.
- `SKreader.py`: Helper class for reading and filtering Semantic KITTI labels.
- `semantic_map/`: Folder where generated semantic maps are stored.
- `results_semanitc/`: Folder for storing localization results.

---

## Getting Started

### 1. Download the KITTI Dataset

Download the KITTI odometry dataset and semantic labels from the [KITTI website](http://www.cvlibs.net/datasets/kitti/).

**Semantic KITTI** is an extension of the KITTI dataset that provides point-wise semantic labels for each LiDAR scan. You need to download both the raw odometry data and the corresponding semantic labels from the [SemanticKITTI website](http://www.semantic-kitti.org/dataset.html#download).

Set the `basedir_odometry` variable in the scripts to the path where you extracted the dataset and labels. Ensure the folder structure matches the requirements of [pykitti](https://github.com/utiasSTARS/pykitti) and [SemanticKITTI](http://www.semantic-kitti.org/).

### 2. Install Dependencies

Install the required Python packages:

```bash
pip install numpy open3d pykitti pyvista matplotlib pandas
```

You also need the [KISS-ICP](https://github.com/PRBonn/kiss-icp) library and its dependencies.  
Install it via pip or from source as described in their repository.

---

### 3. Generate Semantic Maps

Edit `main_create_semanitc_Maps.py` to set your KITTI base directory and desired sequence.  
Run the script to generate semantic maps:

```bash
python main_create_semanitc_maps.py
```

The generated maps will be saved in the `semantic_map/` folder.

---

### 4. Run Localization

Edit `main_localization_kiss-icp.py` to set your KITTI base directory, sequence, and voxel size.  
Run the script to perform localization:

```bash
python main_localization_kiss-icp.py
```

Results and evaluation metrics will be saved in the `results_semanitc/` folder.

---

## Dependencies

- Python 3.8+
- numpy
- open3d
- pykitti
- pyvista
- matplotlib
- pandas
- [KISS-ICP](https://github.com/PRBonn/kiss-icp)
- [SemanticKITTI API & Tools](https://github.com/PRBonn/semantic-kitti-api)

---

## Notes

- Make sure the folder structure of the KITTI dataset matches the expected format (see [pykitti documentation](https://github.com/utiasSTARS/pykitti)).
- The scripts assume Linux-style paths; adjust them if you are on Windows.
- For large sequences, generating and processing maps may require significant memory and disk space.
- The Semantic KITTI labels must be downloaded and placed in the correct folder structure (see [SemanticKITTI instructions](http://www.semantic-kitti.org/dataset.html#download)).

---

## License

This project is for research and educational purposes. Please respect the licenses of the KITTI dataset and all third-party libraries used.

---

## Acknowledgements

- [KITTI Vision Benchmark Suite](http://www.cvlibs.net/datasets/kitti/)
- [SemanticKITTI](http://www.semantic-kitti.org/)
- [KISS-ICP](https://github.com/PRBonn/kiss-icp)
- [pykitti](https://github.com/utiasSTARS/pykitti)
- [SemanticKITTI API & Tools](https://github.com/PRBonn/semantic-kitti-api)

=======
# 🌿 Analysis of Vegetation in Urban & Rural Environments Using KISS-ICP

> **Research project on LiDAR-based localization, semantic information, and vegetation density analysis using KISS-ICP and the SemanticKITTI dataset.**

---

## 🔎 Introduction

This project investigates how **environmental characteristics, particularly vegetation density**, can be analyzed in relation to LiDAR-based localization performance.

The main focus is to study the relationship between:

- 🚗 **Urban and rural environments**
- 🌿 **Vegetation density**
- 🗺️ **Semantic information from LiDAR point clouds**
- 📍 **Robot/vehicle localization**
- 📊 **KISS-ICP localization performance**

The project uses the **SemanticKITTI dataset** and KISS-ICP to generate localization trajectories and analyze the semantic composition of the recorded environments.

---

## 🎯 Main Objectives

- 🗺️ Generate LiDAR-based localization trajectories using **KISS-ICP**
- 🌿 Calculate the vegetation percentage for every LiDAR frame
- 🏙️ Classify individual frames as **Urban or Rural**
- 📊 Analyze semantic point-cloud composition
- 🧱 Separate major semantic classes such as:
  - Road
  - Building
  - Vegetation
  - Other classes
- 📍 Match recorded trajectories with their corresponding geographical locations
- 📈 Investigate how environmental characteristics can be related to localization behavior

---

## 🧠 Methodology

### 1. LiDAR Localization

KISS-ICP is used to estimate the vehicle trajectory from LiDAR scans.

The estimated trajectory is compared with the available ground-truth trajectory to investigate localization behavior.

### 2. Semantic Point-Cloud Analysis

SemanticKITTI labels are used to classify LiDAR points.

Important classes analyzed include:

| Semantic Class | Label ID |
|---|---:|
| 🚗 Road | 40 |
| 🏢 Building | 50 |
| 🌿 Vegetation | 70 |

Additional classes include vehicles, sidewalk, parking, fence, terrain, trunk, poles, traffic signs, and moving objects.

### 3. Vegetation Percentage

For every LiDAR frame:

```
Vegetation Percentage =
(Vegetation Points / Total Points) × 100 
```
This produces a vegetation percentage for every individual frame.

### 4. Urban / Rural Environment Classification

A preliminary threshold of 40% vegetation is used:

```
Vegetation < 40%  → Urban
Vegetation ≥ 40% → Rural
```

The threshold is currently treated as a preliminary classification criterion and can be adjusted based on further analysis.

### 5. Sequence-Level Classification

After classifying individual frames, the number of Urban and Rural frames is compared for each complete sequence.

The environment with the higher number of frames becomes the overall classification of the sequence.

> This provides a majority-based sequence-level classification instead of judging the environment from a single frame.

## 🌈 Vegetation Heatmaps

Vegetation heatmaps are generated by assigning the calculated vegetation percentage to the corresponding vehicle trajectory position.

The heatmap represents vegetation density along the recorded trajectory:

- 🔵 Low vegetation percentage
- 🟢 Medium vegetation percentage
- 🌲 High vegetation percentage

The spatial distribution helps visualize how vegetation changes throughout each sequence.

---

## 🗺️ Geographic Map Matching

The generated trajectories are matched with their corresponding real-world geographical locations.

The objective is to connect:

```
LiDAR Trajectory
       ↓
Estimated / Ground-Truth Position
       ↓
Geographical Coordinates
       ↓
Real-World Map
```

Interactive map visualizations were generated to compare the recorded trajectories with their actual road locations.

## 📊 Semantic Point-Cloud Analysis

For every sequence, the total number of semantic LiDAR points is calculated.

The analysis includes:
- 🌿 Vegetation
- 🛣️ Road
- 🏢 Building
- 🚗 Car
- 🚲 Bicycle
- 🚌 Bus
- 🏍️ Motorcycle
- 🚛 Truck
- 🅿️ Parking
- 🚶 Sidewalk
- 🌳 Trunk
- ⛰️ Terrain
- 🚧 Fence
- 🚦 Traffic Sign
- 💡 Pole
- 🚶 Person
- 🔄 Moving objects
- 📦 Other semantic classes

The previously grouped "Other Points" category was further investigated by separating it into its individual SemanticKITTI classes.

This provides a more detailed description of the environment represented by each sequence.

## 💻 Important Coding Components

Frame-Level Vegetation Calculation

```
vegetation_points = np.sum(labels == VEGETATION_LABEL)

vegetation_percentage = (
    vegetation_points / total_points
) * 100
```

SemanticKITTI Label Extraction

```
labels = np.fromfile(
    label_file,
    dtype=np.uint32
)

semantic = labels & 0xFFFF
```

The lower 16 bits are used to extract the semantic class ID from the SemanticKITTI label.

## Current Results

✅ Completed
 - KISS-ICP localization experiments
 - Estimated and ground-truth trajectory comparison
 - Semantic point-cloud analysis
 - Road / Building / Vegetation point counting
 - Detailed analysis of remaining semantic classes
 - Frame-by-frame vegetation percentage calculation
 - Vegetation heatmap generation
 - Geographic trajectory/map matching
 - Frame-level Urban/Rural classification
 - Sequence-level Urban/Rural classification using majority voting
 - Combined sequence-level analysis into an Excel summary

## 🚧 Current Research Stage

The current research stage focuses on investigating the relationship between:

🌿 Vegetation Density → 🏙️ Environment Type → 📍 Localization Performance

Each LiDAR frame is analyzed individually and assigned a vegetation percentage.

Frames are then classified as:

```
Vegetation < 40%   → Urban
Vegetation ≥ 40%   → Rural
```

The environment of an entire sequence is determined using majority voting across its frames.

The threshold is currently considered a preliminary classification criterion and can be adjusted based on further analysis.
>>>>>>> c72d2b0e98d47e8700f4228259be9bdd13027970
