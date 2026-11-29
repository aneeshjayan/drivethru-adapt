"""Config-driven pipeline: every layer (AEC -> spatial -> denoise -> ASR -> agent) and its parameters come
from configs/pipeline.yaml, and the same builders serve inference (`inference.py`) and evaluation
(`scripts/eval/frontend_compare.py`)."""
