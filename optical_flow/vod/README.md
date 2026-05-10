# Vulnerable Object Detection (VOD)

This repository is dedicated to exploring and implementing vulnerable object detection from helmet cam videos. It emphasizes rapid experimentation, visualization, and utilizing optical flow and various vision models.

## Project Structure

This project follows a structured approach to separate data utilities, model definitions, training loops, and experimentation:

*   **`notebooks/`**: Jupyter notebooks for rough experimentation, data exploration, and visualization.
*   **`src/`**: Main source code package.
    *   `data_utils/`: VOD-specific dataset loaders and preprocessing (assumes common raw data is in the parent directory).
    *   `features/`: Feature extraction, like optical flow and transformations.
    *   `models/`: PyTorch model architectural definitions.
    *   `training/`: Training loops, custom losses, and optimizers.
    *   `evaluation/`: Metrics calculations and validation scripts.
    *   `visualization/`: Utilities for video overlay, bounding box plotting, and debug visualization.
    *   `utils/`: General helper functions for the project.
*   **`config/`**: YAML configuration files for managing experiment hyperparameters and paths.
*   **`weights/`**: Directory for storing local model checkpoints (ignored by Git).
*   **`runs/`**: Directory for storing TensorBoard/W&B logs (ignored by Git).
*   **`scripts/`**: Bash scripts for batch processing, environment setup, or cluster submissions.

## Setup Instructions

1.  **Clone the repository:** (Assuming inside your workspace)
2.  **Environment Setup:** We recommend using `conda` or `venv`.
    ```bash
    python -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    ```
    Or use the provided Makefile:
    ```bash
    make setup
    ```

## Usage

*   **Jupyter Lab:** To start exploring data or prototyping models, run:
    ```bash
    make jupyter
    ```
*   **Training a Model:**
    Use configurations in the `config/` directory to define your experiment, then run your training script (to be added in `scripts/` or `src/training/`).

## Contributing
When adding new features, try to adhere to the existing `src/` modular structure to keep the repository maintainable.
