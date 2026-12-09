"""Entry of one worker process of a split session: python -u -m vqa_runner.worker --spec <spec.json>.

The parent (multigpu.run_session) starts it with CUDA_VISIBLE_DEVICES set to the worker's GPU, HF_HUB_OFFLINE=1 and no
Hugging Face token in its environment; everything else is in the spec file the parent wrote (multigpu.py)."""
from .multigpu import worker_main

if __name__ == "__main__":
    worker_main()
