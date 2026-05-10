# Workspace Objective: Vulnerable Object Detection (VOD)

The primary objective of this workspace is to explore, implement, and experiment with Vulnerable Object Detection from helmet cam videos. The workflow emphasizes rapid prototyping, visualization, optical flow analysis (e.g., Farneback), and utilizing vision models like YOLO.

## Workspace Structure
- **`data/`**: Scripts for dataset analysis, chunking, splitting, and extracting statistics from raw videos.
- **`optical_flow/vod/`**: The main codebase for VOD models and experiments.
  - `docs/`: Hierarchical documentation hub.
    - `overview.md`: High-level project summary and architectural goals (Level 1).
    - `experiments/`: Experiment logs, hypotheses, and recorded learnings (Level 2).
  - `config/`: Configuration management.
    - `base/`: Default hyperparameters.
    - `experiments/`: Frozen, run-specific YAMLs (Level 3).
  - `notebooks/`: Segmented by intent: `eda/` (data), `prototypes/` (scratchpads), `analysis/` (evaluation).
  - `src/`: Modular package (`data_utils`, `features`, `models`, `training`, `evaluation`, `visualization`, `utils`).
  - `scripts/`: Bash scripts for batch processing and environment setup.
  - `weights/` & `runs/`: Directories for model checkpoints and logs (Ignored by Git).

---

## Agent Rules

- **Context Placement:** When creating or modifying code for models, data loading, or training, ensure it is placed within the appropriate module under `optical_flow/vod/src/`. Do not clutter the project root or the `data/` folder with core model logic.
- **Git Hygiene:** Never stage or commit model weights, large dataset CSVs (like `video_stats.csv`), or TensorBoard logs. Respect existing `.gitignore` configurations for `weights/` and `runs/`.
- **Proactive Validation:** Always check if configured data paths exist before initiating processing or training runs, as datasets are typically large and stored externally.
- **Environment Awareness:** The project relies on Python, PyTorch, OpenCV, and Ultralytics YOLO. Assume environments are managed via `conda` or `venv` and check for the availability of dependencies before running code.

---

## Code Rules

- **Modularity & Separation of Concerns:** Adhere to the established directory structure. Keep the core model and training logic inside `optical_flow/vod/src/` logically separated.
- **Experimentation vs Production:** Use `optical_flow/vod/notebooks/` exclusively for rough prototyping, data exploration, and visual debugging. Any stable, reusable logic must be migrated to the `src/` modules.
- **Configuration Management:** Use YAML configurations in `optical_flow/vod/config/` for managing hyperparameters and paths rather than hardcoding them in scripts.
- **Idiomatic Python:** Follow clean, explicit, and type-safe Python practices. Utilize appropriate error handling when processing large datasets or reading video files.

---

## Data Rules

- **External Data Paths:** Raw datasets are large and often located outside the main repository (e.g., `/media/prabhat-kumar/...`). Always rely on absolute paths or configuration files to reference these external datasets.
- **Batch Processing & Resumption:** Data analysis scripts (e.g., processing video frames) must include chunking, periodic saving, and resumption mechanisms to prevent data loss on failure (as demonstrated in `analyze_videos.py`).
- **Standardized Preprocessing:** Apply consistent preprocessing steps. For example, resize frames (e.g., to 640x480) for faster processing with OpenCV/YOLO, and use standard frame sampling intervals when computing optical flow.

---

## Documentation Rules

- **Hierarchical Knowledge Base:** Document findings in a top-down approach so that knowledge is easily navigable from broad summaries to highly specific configurations:
  1. **Executive Overview (Level 1):** Maintain a high-level summary (e.g., `docs/experiments_overview.md`) tracking overall project progress, major conceptual milestones, and cumulative strategy.
  2. **Experiment Summaries (Level 2):** Group related experiments into dedicated logs (e.g., `docs/experiments/optical_flow_baselines.md`). Document the hypothesis, methodology, summary of results, and key takeaways.
  3. **Granular Artifacts (Level 3):** Link to specific, reproducible artifacts like W&B/TensorBoard logs in `runs/`, executed `notebooks/`, and frozen `config/` YAML files. Do not copy massive outputs into markdown; reference them instead.
- **Structured Experiment Entries:** Every significant experiment iteration must be documented with a consistent format: Date, Hypothesis/Goal, Method (with links to configs/scripts), Key Metrics, and clear **Learnings**.
- **Preserve Negative Results:** Explicitly log failed approaches, dead-ends, and *why* they failed in the "Learnings" section. This builds long-term institutional memory and prevents repeating redundant efforts.
- **Living Documentation (README):** The root `README.md` must be treated as a live document. After every significant milestone or change in project direction, update the "Current Status & Progress" and "Future Plans" sections to reflect the actual state of the project.
