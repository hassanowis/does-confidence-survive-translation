import sys
from pathlib import Path

# make the package importable as `analysis` (code/ on the path)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
