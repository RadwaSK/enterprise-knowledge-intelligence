"""Repository hygiene that has bitten before (no git needed)."""

from app.config import REPO_ROOT


def _rules() -> list[str]:
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def test_runtime_storage_is_ignored_only_at_the_repository_root() -> None:
    """Finding 5: a bare `storage/` rule would also hide the source package `app/storage/`."""
    rules = _rules()
    assert "/storage/" in rules
    assert "storage/" not in rules and "**/storage/" not in rules and "storage" not in rules
    assert (REPO_ROOT / "backend" / "app" / "storage" / "__init__.py").is_file()


def test_secrets_models_and_local_artifacts_stay_ignored() -> None:
    rules = _rules()
    for expected in (".env", "models/", "node_modules/", "evaluation/results/"):
        assert expected in rules, expected
    assert "!.env.example" in rules
