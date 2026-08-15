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


