"""Settings from the environment and the file ``.env``."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

EXAMPLE = Path(__file__).resolve().parent.parent
ENV_FILE = EXAMPLE / ".env"
DATA = EXAMPLE / "data"

API_KEY = "GOOGLE_API_KEY"
MODEL = "GEMINI_MODEL"
# Stable, with function calling and a free tier, when checked on 2027-01-01:
# https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite
DEFAULT_MODEL = "gemini-3.5-flash-lite"


class ConfigurationError(Exception):
    """The settings do not allow to call Gemini. The message says what to do."""


@dataclass(frozen=True, slots=True)
class Settings:
    """What is needed to call Gemini. The key is hidden when this is printed."""

    api_key: SecretStr
    model: str = DEFAULT_MODEL


def load_settings(
    env_file: Path | None = None, environment: Mapping[str, str] | None = None
) -> Settings:
    """Read the settings. A variable of the environment wins over the file.

    The file is not copied into the environment, so child processes and tools
    do not see the key.

    Raises:
        ConfigurationError: If there is no API key.
    """
    env_file = ENV_FILE if env_file is None else env_file
    environment = os.environ if environment is None else environment
    file = dotenv_values(env_file)

    def read(name: str) -> str:
        return (environment.get(name) or file.get(name) or "").strip()

    api_key = read(API_KEY)
    if not api_key:
        raise ConfigurationError(
            f"{API_KEY} is not set. Create a key at https://aistudio.google.com/apikey, then set "
            f"the variable, or copy .env.example to {env_file} and add the key there."
        )
    return Settings(SecretStr(api_key), read(MODEL) or DEFAULT_MODEL)
