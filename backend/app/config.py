from __future__ import annotations

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "SE374 Decentralized Swarm Brain Tumor Segmentation API"
    API_V1_PREFIX: str = "/api/v1"

    DATABASE_URL: str = "postgresql+psycopg2://postgres:postgres@127.0.0.1:5432/se374_swarm"
    JWT_SECRET: str = "se374-dev-super-secret-change-in-production-2026"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = 720  # 12 hours

    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    # Paths & AI integration
    PROJECT_ROOT: str = str(_PROJECT_ROOT)
    AI_MODULE_DIR: str = str(_PROJECT_ROOT / "ai-module")
    AI_PYTHON: str = os.environ.get(
        "AI_PYTHON", "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"
    )
    STORAGE_ROOT: str = str(_PROJECT_ROOT / "storage")
    GENESIS_DIR: str = str(_PROJECT_ROOT / "ai-module" / "configs" / "swarm_genesis")
    CHECKPOINT_PATH: str = str(_PROJECT_ROOT / "ai-module" / "stage2_ft_best.pt")
    CHECKPOINTS_OUT_DIR: str = str(_PROJECT_ROOT / "ai-module" / "checkpoints_out")
    INFERENCE_SERVICE_URL: str = "http://127.0.0.1:8001"
    SWARM_HOST_MODE: str = "local"  # "local" or "docker"
    DYNAMIC_NODE_PORT_START: int = 50055

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
