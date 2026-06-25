"""Single-source application configuration.

Every module reads config through ``get_settings()`` — never via ``os.environ``
directly. Values come from environment variables (or a local ``.env``), so the
same image behaves differently across dev / Spaces without code changes.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    app_name: str = "Uzbek STT"
    version: str = "0.1.0"
    environment: str = "production"

    # Public demo, no auth (see features/uzbek-stt.md §7.4); a permissive CORS
    # policy is intentional here and revisited if an API-key mode is ever added.
    cors_origins: list[str] = ["*"]

    # HF Spaces (Docker SDK) routes traffic to this port by default.
    # Keep in lockstep with Dockerfile (--port/EXPOSE) and README `app_port`.
    port: int = 7860

    # Audio guards (§7.1) — single-source; read by app/audio.py from M2 on.
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB, checked before decode -> 413
    max_audio_seconds: float = 30.0  # checked after decode -> 400

    # Rate limit (§7.3) — slowapi limit string; read by the limiter from M3 on.
    rate_limit: str = "30/minute"

    # Engine model IDs (§5) — single-source; only app/engines/ imports the ML libs.
    fast_model_id: str = "BlueRaccoon/whisper-small-uz"
    accurate_model_id: str = "islomov/rubaistt_v2_medium"

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
