"""Worker command for the multi-GPU tests (not a test module): python -u mgpu_worker_entry.py --spec <spec.json>.

With STUDY_TEST_FAKE_MODEL=1 it installs the deterministic stand-in model of mgpu_fakes.py (shared-venv tests);
otherwise the real (tiny) models load. It always installs the test hooks (mgpu_fakes.install_test_hooks), then runs
the real worker entry vqa_runner.multigpu.worker_main."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import mgpu_fakes  # noqa: E402

argv = sys.argv[1:]
spec = json.loads(Path(argv[argv.index("--spec") + 1]).read_text(encoding="utf-8"))
if os.environ.get("STUDY_TEST_FAKE_MODEL") == "1":
    mgpu_fakes.install(setattr, spec["args"]["model_key"], spec["args"]["bundle"])
mgpu_fakes.install_test_hooks(setattr, spec)

from vqa_runner.multigpu import worker_main  # noqa: E402

worker_main(argv)
