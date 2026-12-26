from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class FlowEvoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLOWEVO_", extra="ignore")

    CMLRA_REPO_ROOT: Path = Path("/home/ll/lmy/tfe-gnn/TFE-GNN-main/pyg-TFE-GNN-class")
    DATASET_NAME: str = "tls-uu-cal"
    ARRIVAL_ORDER: str = "O0"
    DEVICE: str = "cuda:0"

    DATA_DIR: Path = Path("data/flowevo")
    SQLITE_PATH: Path = Path("data/flowevo/flowevo.db")
    CHECKPOINT_ROOT: Path = Path("/mnt/hdd/lmydata/pygcheckpoints/cm_lra_tfegnn")

    OOD_DISTANCE_THRESHOLD: float = 0.35
    MIN_CLUSTER_SIZE: int = 15

    MAX_OLD_ACC_DROP: float = 0.02
    MIN_NEW_CLASS_ACC: float = 0.85
    MAX_LATENCY_INCREASE_RATIO: float = 0.10
    REQUIRE_RELOAD_CHECK: bool = True

    MCP_SERVER_URL: str = "http://127.0.0.1:8010/mcp"
    MCP_TRANSPORT: str = "streamable_http"
    DATA_PLANE_URL: str = "http://127.0.0.1:8020"
    STRICT_DATA_PLANE: bool = False

    DEFAULT_CHANNEL_RANK: int = 64
    DEFAULT_TIME_RANK: int = 10
    DEFAULT_LORA_RANK: int = 64
    DEFAULT_LORA_ALPHA: int = 128


settings = FlowEvoSettings()
