from dataclasses import dataclass
from pathlib import Path


@dataclass
class WECConfig:
    SIZE: int = 640
    GEN_DIM: int = 48
    GEN_IN_CHANNELS: int = 3
    GEN_OUT_CHANNELS: int = 1
    MATCHER_NAME: str | None = None
    DEBUG_PASSTHROUGH: bool = False
    ELOFTR_PATH_WEIGHTS: str | Path = Path("weights/eloftr_outdoor.ckpt")
    ELOFTR_TRAIN_COARSE_PERCENT: float = 0.3
    ELOFTR_TRAIN_PAD_NUM_GT_MIN: int = 64
    ELOFTR_THRESHOLD: float = 0.1
    DEVICE: str = "cuda"
    DEBUG_EDGES: bool = False
