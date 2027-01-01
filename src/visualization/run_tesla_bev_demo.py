"""
Backwards-compatible entry point.

The Surround BEV demo implementation now lives in
`src.visualization.run_surround_bev_demo`. This thin wrapper preserves the old
`run_tesla_bev_demo` name so existing scripts, docs, and muscle memory keep
working. It simply forwards to the new module's `main()`.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.visualization.run_surround_bev_demo import main  # noqa: E402

if __name__ == "__main__":
    main()