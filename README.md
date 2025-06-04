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

