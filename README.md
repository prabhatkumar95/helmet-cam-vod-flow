# Helmet Cam VOD Flow 🪖📹

## Overview
**Helmet Cam VOD Flow** is a modular framework for **Vulnerable Object Detection (VOD)** from helmet-mounted camera footage. The project focuses on improving the safety of vulnerable road users by combining state-of-the-art vision models (YOLO) with temporal motion features extracted via **Optical Flow**.

This repository manages the entire lifecycle of the project—from large-scale data analysis and stratified dataset sampling to modular model training and evaluation.

---

## 🚀 Current Status & Progress

### 🏗️ Workspace Setup
- [x] Hierarchical project structure established.
- [x] Comprehensive workspace rules defined in `GEMINI.md`.
- [x] Initialized Git repository with strict privacy rules (`.gitignore`).
- [x] Remote repository linked and initial baseline pushed.

### 📊 Data Engineering
- [x] **Video Analysis**: Processed 4,283 videos to extract brightness, movement (Optical Flow), and traffic density (YOLO).
- [x] **Stratified Sampling**: Implemented a nested subsetting strategy (100 -> 500 -> Full).
- [x] **Dataset Splits**: Generated diverse Train/Val/Test splits for 100 and 500 video subsets.
- [x] **EDA**: Completed initial statistical analysis and consistency verification in Jupyter.

### 🧠 Model & Features
- [x] Implement robust Optical Flow feature extraction and caching pipeline (subset `100` complete: 99 valid videos, 86,525 frame/flow pairs).
- [x] Implement `CachedVODDataset` for efficient PyTorch data loading.
- [x] Define baseline model architecture for VOD (`VODFusionModel` using YOLOv8n P5 backbone + `FlowEncoder`).
- [x] Initialize training & evaluation pipeline (`train.py`, `evaluate.py`, YOLOv8n VRU pseudo-labeling; 2-epoch smoke test achieved **0.8657 F1 / 0.9121 AUC** on test @ stride 30).

---

## 📂 Project Structure

- **`data/`**: Scripts for video analysis, statistics extraction, and dataset splitting.
- **`optical_flow/vod/`**: Core VOD research and development.
  - `src/`: Modular source code (features, models, training, visualization).
  - `docs/`: Hierarchical documentation (High-level overviews to granular experiment logs).
  - `config/`: Centralized hyperparameter and path management.
  - `notebooks/`: Exploratory Data Analysis and rapid prototyping scratchpads.
- **`GEMINI.md`**: Project-specific agent rules and engineering standards.

---

## 🗺️ Future Plans
1. **Feature Engineering**: Develop a specialized pipeline for extracting and caching Optical Flow features for the stratified subsets.
2. **Baseline Development**: Train an initial VOD model using the 100-video subset to establish a performance baseline.
3. **Scaling**: Incrementally scale training to the 500-video subset and finally the full dataset.
4. **Visualization**: Create an interactive dashboard for visualizing model predictions overlaid with optical flow vectors.

---

## 🛠️ Getting Started
*Detailed setup instructions coming soon.* 
Refer to `GEMINI.md` for workspace standards.
