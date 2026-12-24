from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from aiod import profiles, state
from aiod.cli import app

runner = CliRunner()


@pytest.fixture
def sizing_calls(monkeypatch):
    """Run `spin` as far as sizing, recording the context it was asked to size."""
    settings = SimpleNamespace(
        vllm_api_key="fake", hf_token=None, ttl_hours=2.0, max_price=1.0,
        vast_api_key="fake", runpod_api_key="",
    )
    monkeypatch.setattr("aiod.cli.Settings.load", staticmethod(lambda: settings))
    monkeypatch.setattr(profiles, "get", lambda name: None)
    monkeypatch.setattr(state, "load", lambda: None)
    calls = []

    def fake_size_any(*args, **kwargs):
        calls.append(kwargs["context_len"])
        raise SystemExit(0)

    monkeypatch.setattr("aiod.cli.size_any", fake_size_any)
    return calls


def test_context_that_is_not_a_number_is_a_usage_error(sizing_calls):
    r = runner.invoke(app, ["spin", "org/model", "--context", "32k", "--yes"])
    assert r.exit_code == 2
    assert "32k" in r.output
    assert sizing_calls == []


@pytest.mark.parametrize(("args", "expected"), [([], None), (["--context", "auto"], None),
                                                (["--context", "16384"], 16384)])
def test_context_accepts_auto_or_a_number(sizing_calls, args, expected):
    r = runner.invoke(app, ["spin", "org/model", *args, "--yes"])
    assert r.exit_code == 0
    assert sizing_calls == [expected]
