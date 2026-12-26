"""Run robot capture from this source checkout."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from paradex.dataset_acqusition.robot_capture.cli import main

    main()
