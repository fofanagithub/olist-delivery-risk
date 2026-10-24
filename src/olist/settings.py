"""Runtime configuration, read from environment variables (12-factor style).

Every setting has a local-development default so that `make` targets work against the
docker-compose stack without extra configuration. Production values come from `.env`
or the orchestrator's secret store, never from code.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OLIST_", env_file=".env", extra="ignore")

    # --- Warehouse -------------------------------------------------------------------
    pg_host: str = "localhost"
    pg_port: int = 5432
    pg_user: str = "olist"
    pg_password: SecretStr = SecretStr("olist")
    pg_database: str = "warehouse"

    # --- Data ------------------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data" / "raw"
    # Evaluation reports & figures (versioned in git so the README can show them).
    report_dir: Path = PROJECT_ROOT / "reports"

    # --- MLflow ----------------------------------------------------------------------
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000",
        validation_alias="MLFLOW_TRACKING_URI",
    )
    mlflow_experiment: str = "olist-late-delivery"
    registered_model_name: str = "olist_late_delivery"
    champion_alias: str = "champion"

    # --- API -----------------------------------------------------------------------
    # Protects POST /v1/model/reload. Unset = no protection (local development only).
    admin_token: SecretStr | None = None

    # --- Modelling -------------------------------------------------------------------
    random_seed: int = 42
    # Share of each day's orders customer care can contact (daily alert quota).
    alert_capacity: float = 0.10

    @property
    def pg_dsn(self) -> str:
        """libpq connection string (psycopg 3)."""
        return (
            f"host={self.pg_host} port={self.pg_port} dbname={self.pg_database} "
            f"user={self.pg_user} password={self.pg_password.get_secret_value()}"
        )

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"postgresql+psycopg://{self.pg_user}:{self.pg_password.get_secret_value()}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_database}"
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
