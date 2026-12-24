"""The README and changelog have to match the package that is published."""

import inspect
import re
from pathlib import Path

from aiod.sizing import auto_context_for_offer

ROOT = Path(__file__).resolve().parent.parent


def _project_field(name: str) -> str:
    # tomllib is 3.11+, and CI also runs on 3.10.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(rf'^{name} = "([^"]+)"', pyproject, re.M).group(1)


def test_readme_leads_with_the_pypi_install():
    install = (ROOT / "README.md").read_text(encoding="utf-8").split("\n## Install\n", 1)[1]
    first_block = re.search(r"```bash\n(.*?)```", install, re.S).group(1)
    assert first_block.strip() == f"pipx install {_project_field('name')}"


def test_changelog_has_an_entry_for_the_current_version():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"\n## {_project_field('version')}\n" in changelog


def test_changelog_calls_auto_context_an_estimate_with_the_real_limits():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    entry = re.search(r"- `aiod spin --context auto`.*?(?=\n- )", changelog, re.S).group(0)
    limits = inspect.signature(auto_context_for_offer).parameters
    assert "estimates" in entry
    assert "that fits" not in " ".join(entry.split())
    assert f"{limits['floor'].default:,}" in entry
    assert f"{limits['cap'].default:,}" in entry
