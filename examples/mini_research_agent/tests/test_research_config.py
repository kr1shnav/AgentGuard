import pytest
from src.config import DEFAULT_MODEL, EXAMPLE, ConfigurationError, load_settings


@pytest.mark.parametrize("environment", [{}, {"GOOGLE_API_KEY": ""}, {"GOOGLE_API_KEY": "  "}])
def test_missing_key_is_an_actionable_error(tmp_path, environment) -> None:
    with pytest.raises(ConfigurationError, match="GOOGLE_API_KEY is not set.*aistudio") as error:
        load_settings(tmp_path / ".env", environment)
    assert str(tmp_path / ".env") in str(error.value)


def test_environment_wins_over_file(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    file = tmp_path / ".env"
    file.write_text("GOOGLE_API_KEY=from-file\nGEMINI_MODEL=file-model\n", encoding="utf-8")
    settings = load_settings(file)
    assert (settings.api_key.get_secret_value(), settings.model) == ("from-file", "file-model")
    settings = load_settings(file, {"GOOGLE_API_KEY": "from-environment"})
    assert settings.api_key.get_secret_value() == "from-environment"
    assert settings.model == "file-model"


def test_key_is_hidden_and_model_has_a_default(tmp_path) -> None:
    settings = load_settings(tmp_path / ".env", {"GOOGLE_API_KEY": "very-secret"})
    assert settings.model == DEFAULT_MODEL
    assert "very-secret" not in f"{settings} {settings!r}"


def test_example_file_has_no_key(tmp_path) -> None:
    text = (EXAMPLE / ".env.example").read_text(encoding="utf-8")
    assert "\nGOOGLE_API_KEY=\n" in text
    assert f"\nGEMINI_MODEL={DEFAULT_MODEL}\n" in text
    with pytest.raises(ConfigurationError):
        load_settings(EXAMPLE / ".env.example", {})
