"""The provider adapter lab: the starter classes fail the tests until they are written.

Each test runs pytest in a child process with DESKMATE_ADAPTER set, the way a learner does.
Nothing here calls a real API: the starter raises before a request is sent, and the key
given to the child process is not a real one.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from deskmate.llm import get_provider, load_adapter, user
from deskmate.llm.base import Provider

ROOT = Path(__file__).resolve().parents[1]
CLAUDE_STARTER = "labs.provider_adapter.claude_adapter:ClaudeAdapter"
OPENAI_STARTER = "labs.provider_adapter.openai_adapter:OpenAIAdapter"
CLAUDE_SOLUTION = "deskmate.llm.anthropic_provider:AnthropicProvider"
OPENAI_SOLUTION = "deskmate.llm.openai_provider:OpenAIProvider"


def run_pytest(adapter, *args):
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(
        DESKMATE_ADAPTER=adapter,
        ANTHROPIC_API_KEY="not-a-real-key",
        OPENAI_API_KEY="not-a-real-key",
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    return done.stdout + done.stderr


@pytest.mark.parametrize(
    ("adapter", "select", "class_name", "failed"),
    [
        (CLAUDE_STARTER, "claude", "ClaudeAdapter", 6),
        (OPENAI_STARTER, "openai", "OpenAIAdapter", 4),
    ],
)
def test_starter_fails_the_shape_tests_and_says_why(adapter, select, class_name, failed):
    out = run_pytest(adapter, "tests/test_wire.py", "-k", select)
    assert f"{failed} failed" in out, out
    assert " passed" not in out, out
    assert f"NotImplementedError: {class_name}.complete is not written yet" in out
    assert f"NotImplementedError: {class_name}.stream is not written yet" in out
    assert f"NotImplementedError: {class_name}.structured is not written yet" in out
    assert "See labs/provider_adapter/README.md." in out


@pytest.mark.parametrize(
    ("adapter", "select", "passed"),
    [(CLAUDE_SOLUTION, "claude", 8), (OPENAI_SOLUTION, "openai", 5)],
)
def test_solution_passes_the_shape_tests_when_named_the_same_way(adapter, select, passed):
    out = run_pytest(adapter, "tests/test_wire.py", "-k", select)
    assert f"{passed} passed" in out, out
    assert "failed" not in out, out


def test_starter_fails_all_four_contract_tests_before_any_request_is_sent():
    out = run_pytest(CLAUDE_STARTER, "--live", "tests/conformance")
    assert "4 failed" in out, out
    assert "NotImplementedError: ClaudeAdapter.complete is not written yet" in out
    assert "Connection" not in out and "401" not in out  # nothing reached the network


def test_starters_have_the_interface():
    for path in (CLAUDE_STARTER, OPENAI_STARTER):
        adapter = load_adapter(path)
        assert isinstance(adapter(client=object()), Provider)


def test_get_provider_accepts_a_class_path(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "deskmate.llm.fake:FakeProvider")
    assert get_provider().complete([user("hello")]).text == "echo: hello"

    # In replay mode the class is not built, and recordings are filed under its `name`.
    monkeypatch.setenv("LLM_PROVIDER", CLAUDE_STARTER)
    monkeypatch.setenv("DESKMATE_REPLAY", "replay")
    monkeypatch.setenv("DESKMATE_RECORDINGS", str(tmp_path))
    replay = get_provider()
    assert replay.name == "anthropic" and replay.dir == tmp_path / "anthropic"


def test_a_bad_class_path_says_what_is_wrong():
    with pytest.raises(ValueError, match="package.module:ClassName"):
        load_adapter("labs.provider_adapter.claude_adapter")
    with pytest.raises(ValueError, match="run from the repository root"):
        load_adapter("no_such_module:Thing")
    with pytest.raises(ValueError, match="has no class 'Nope'"):
        load_adapter("deskmate.llm.fake:Nope")
    with pytest.raises(ValueError, match="unknown provider"):
        get_provider("nope")
