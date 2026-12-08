from __future__ import annotations

import os
from pathlib import Path
from threading import Lock
from typing import List, Optional

from dotenv import load_dotenv


class Settings:
    """Thread-safe singleton holding application and integration settings."""

    _instance: Optional[Settings] = None
    _lock: Lock = Lock()
    _initialized: bool = False

    def __new__(cls) -> Settings:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            self._load()
            self._initialized = True

    def _load(self) -> None:
        load_dotenv()

        def read_csv_setting(name: str) -> List[str]:
            return [
                value.strip()
                for value in os.getenv(name, "").split(",")
                if value.strip()
            ]

        # Qdrant configuration
        self.qdrant_cluster_name: str = os.getenv("QDRANT_CLUSTER_NAME", "diag-knowledge-base").strip()
        self.qdrant_url: str = (
            os.getenv("QDRANT_URL") or os.getenv("QDRANT_CLUSTER_ENDPOINT") or ""
        ).strip()
        self.qdrant_api_key: Optional[str] = os.getenv("QDRANT_API_KEY", "").strip() or None
        self.qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "home_ro_knowledge").strip()
        raw_collections = os.getenv("QDRANT_COLLECTIONS", "").strip()
        if raw_collections:
            self.qdrant_collections: List[str] = [
                col.strip() for col in raw_collections.split(",") if col.strip()
            ]
        else:
            self.qdrant_collections = [self.qdrant_collection] if self.qdrant_collection else []

        # Gemini LLM & dense embedding configuration
        self.gemini_api_keys: List[str] = read_csv_setting("GEMINI_API_KEYS")
        if not self.gemini_api_keys:
            legacy_llm_key = (
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
            ).strip()
            self.gemini_api_keys = [legacy_llm_key] if legacy_llm_key else []
        self.gemini_api_key: str = (
            self.gemini_api_keys[0] if self.gemini_api_keys else ""
        )

        self.gemini_vlm_api_keys: List[str] = read_csv_setting("GEMINI_VLM_API_KEYS")
        if not self.gemini_vlm_api_keys:
            legacy_vlm_key = os.getenv("GEMINI_VLM_API_KEY", "").strip()
            self.gemini_vlm_api_keys = [legacy_vlm_key] if legacy_vlm_key else []
        self.gemini_vlm_api_key: str = (
            self.gemini_vlm_api_keys[0] if self.gemini_vlm_api_keys else ""
        )

        self.gemini_vlm_models: List[str] = read_csv_setting("GEMINI_VLM_MODELS")
        if not self.gemini_vlm_models:
            self.gemini_vlm_models = [
                os.getenv("GEMINI_VLM_MODEL", "gemini-4-hydrogen").strip()
            ]
        self.gemini_vlm_model: str = self.gemini_vlm_models[0]

        self.gemini_llm_models: List[str] = read_csv_setting("GEMINI_LLM_MODELS")
        if not self.gemini_llm_models:
            self.gemini_llm_models = [
                os.getenv("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite").strip()
            ]
        self.gemini_llm_model: str = self.gemini_llm_models[0]
        self.gemini_embedding_model: str = os.getenv(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip()
        self.embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "768"))

        # Sparse vector & dataset seeding configuration
        self.sparse_model: str = os.getenv("SPARSE_MODEL", "Qdrant/bm25").strip()
        self.ro_dataset_path: Path = Path(os.getenv("RO_DATASET_PATH", "home_ro_dataset_30.json"))
        self.batch_size: int = int(os.getenv("BATCH_SIZE", "16"))

        # Roboflow vision inference configuration
        self.roboflow_api_url: str = os.getenv(
            "ROBOFLOW_API_URL", "https://serverless.roboflow.com"
        ).strip()
        self.roboflow_api_key: str = os.getenv("ROBOFLOW_API_KEY", "").strip()
        self.roboflow_ro_workspace: str = os.getenv(
            "ROBOFLOW_RO_WORKSPACE", "naresh-kumar-ww1n6"
        ).strip()
        self.roboflow_ro_workflow_id: str = os.getenv(
            "ROBOFLOW_RO_WORKFLOW_ID", "ro-diagnosis-model"
        ).strip()
        self.roboflow_pc_workspace: str = os.getenv("ROBOFLOW_PC_WORKSPACE", "").strip()
        self.roboflow_pc_workflow_id: str = os.getenv("ROBOFLOW_PC_WORKFLOW_ID", "").strip()
        self.roboflow_pc_model_id: str = os.getenv("ROBOFLOW_PC_MODEL_ID", "").strip()
        self.roboflow_automotive_model_id: str = os.getenv("ROBOFLOW_AUTOMOTIVE_MODEL_ID", "").strip()

        self.logging_enabled: bool = os.getenv("LOGGING_ENABLED", "1").strip().lower() in {"1","true","yes","on"}

    def get_qdrant_collection(self, canonical_domain: str) -> Optional[str]:
        """Resolve `<canonical_domain>_knowledge` if present in configured collections."""
        target = f"{canonical_domain}_knowledge"
        if target in self.qdrant_collections:
            return target
        return None

    def reload(self) -> Settings:
        """Reload configuration from environment variables and .env."""
        with self._lock:
            self._load()
            self._initialized = True
        return self


settings = Settings()
