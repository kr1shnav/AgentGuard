"""One real question to Gemini, which can cost money. Skipped unless you enable it:

set AGENTGUARD_GEMINI_SMOKE_TEST=1 and have a key in GOOGLE_API_KEY or .env.
"""

import os
from uuid import uuid4

import pytest
from src.agent import ask, create_agent
from src.config import ConfigurationError, load_settings

from agentguard.config import StorageConfig
from agentguard.core import RunStatus
from agentguard.storage import create_storage_backend
from agentguard.testing import load_execution

ENABLE = "AGENTGUARD_GEMINI_SMOKE_TEST"


@pytest.mark.skipif(os.environ.get(ENABLE) != "1", reason=f"calls Gemini; set {ENABLE}=1")
def test_gemini_answers_from_the_knowledge_base(tmp_path) -> None:
    try:
        settings = load_settings()
    except ConfigurationError as error:
        pytest.skip(str(error))
    run_id = uuid4()
    with create_storage_backend(StorageConfig(tmp_path / "smoke.sqlite")) as storage:
        answer = ask(
            create_agent(settings),
            "On which date did Voyager 1 cross the heliopause?",
            storage=storage,
            run_id=run_id,
        )
        execution = load_execution(storage, run_id)
    assert "2012" in answer and "- [space-001]" in answer
    assert execution.run.status is RunStatus.COMPLETED
    figures = execution.figures()
    assert "search_knowledge_base" in figures.tool_calls
    assert figures.model_calls >= 2
    assert figures.total_tokens > 0
