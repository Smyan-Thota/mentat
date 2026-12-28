"""Configuration and cross-platform path discovery for Mentat."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


DEFAULT_MODEL_NAME = "bge-base-en-v1.5"


def default_data_dir() -> Path:
    env = os.environ.get("MENTAT_DATA_DIR")
    if env:
        return Path(env).expanduser()
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library/Application Support/mentat"
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg).expanduser() if xdg else home / ".local/share") / "mentat"


def default_config_path() -> Path:
    env = os.environ.get("MENTAT_CONFIG")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "mentat/config.toml"


@dataclass
class MentatConfig:
    data_dir: Path = field(default_factory=default_data_dir)
    repos: dict[str, Path] = field(default_factory=dict)
    memory_dirs: list[Path] = field(default_factory=list)
    github_repos: list[str] = field(default_factory=list)
    model_dir: Path | None = None
    claude_dir: Path = field(default_factory=lambda: Path.home() / ".claude/projects")
    codex_dir: Path = field(default_factory=lambda: Path.home() / ".codex")
    cursor_dir: Path = field(default_factory=lambda: Path.home() / ".cursor/projects")
    grok_dir: Path = field(default_factory=lambda: Path.home() / ".grok")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "mentat.sqlite3"

    @property
    def imports_dir(self) -> Path:
        return self.data_dir / "imports"

    @property
    def reviews_dir(self) -> Path:
        return self.data_dir / "reviews"

    def default_memory_globs(self) -> list[tuple[Path, str]]:
        """Built-in curated memory locations plus any user-configured Markdown dirs."""
        globs: list[tuple[Path, str]] = [
            (self.grok_dir / "memory-v2/global/topics", "*.md"),
            (self.grok_dir / "memory-v2/workspaces", "*/topics/*.md"),
            (self.claude_dir, "*/memory/*.md"),
        ]
        for extra in self.memory_dirs:
            globs.append((extra, "**/*.md"))
        return globs


def load_config(path: Path | None = None) -> MentatConfig:
    cfg_path = (path or default_config_path()).expanduser()
    cfg = MentatConfig()
    if not cfg_path.is_file() or tomllib is None:
        return cfg

    raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    if "data_dir" in raw:
        cfg.data_dir = Path(str(raw["data_dir"])).expanduser()
    if "model_dir" in raw and raw["model_dir"]:
        cfg.model_dir = Path(str(raw["model_dir"])).expanduser()
    if isinstance(raw.get("repos"), dict):
        cfg.repos = {str(k): Path(str(v)).expanduser() for k, v in raw["repos"].items()}
    if isinstance(raw.get("memory_dirs"), list):
        cfg.memory_dirs = [Path(str(p)).expanduser() for p in raw["memory_dirs"]]
    if isinstance(raw.get("github_repos"), list):
        cfg.github_repos = [str(r) for r in raw["github_repos"]]

    sources = raw.get("sources")
    if isinstance(sources, dict):
        if "claude_dir" in sources:
            cfg.claude_dir = Path(str(sources["claude_dir"])).expanduser()
        if "codex_dir" in sources:
            cfg.codex_dir = Path(str(sources["codex_dir"])).expanduser()
        if "cursor_dir" in sources:
            cfg.cursor_dir = Path(str(sources["cursor_dir"])).expanduser()
        if "grok_dir" in sources:
            cfg.grok_dir = Path(str(sources["grok_dir"])).expanduser()
    return cfg


SAMPLE_CONFIG = """\
# Mentat configuration (~/.config/mentat/config.toml)
# Leave paths commented out to use platform defaults.

# data_dir = "~/.local/share/mentat"
# model_dir = "~/.local/share/mentat/models/bge-base-en-v1.5"

# Additional Markdown directories to index as high-priority curated memory:
memory_dirs = []

# GitHub repositories ("owner/repo") to sync PR reviews & inline comments via `gh`:
github_repos = []

# Local Git checkouts to index and verify commit ancestry against:
[repos]
# myapp = "~/code/myapp"
"""
