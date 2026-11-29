from pathlib import Path
from typing import override

from harnessed.errors import ConfigError
from harnessed.runtime.plugin import Plugin
from harnessed.skills import Skill, SkillDirectory, SkillSource
from harnessed.skills.files import require_yaml


class Skills(Plugin):
    """Contribute an application's own skills; plugins bring theirs through ``skills()``."""

    def __init__(self, *sources: str | Path | Skill | SkillDirectory) -> None:
        super().__init__()
        if any(not isinstance(source, str | Path | Skill | SkillDirectory) for source in sources):
            raise ConfigError(
                "Skill sources must be folders, Skill.from_dir(...) or inline Skill values"
            )
        if any(not isinstance(source, Skill) for source in sources):
            require_yaml()
        self.sources = tuple(sources)

    @override
    def skills(self) -> list[SkillSource]:
        return [_resolved(source) for source in self.sources]


def _resolved(source: str | Path | Skill | SkillDirectory) -> SkillSource:
    """Anchor an application's relative folders at its working directory."""
    match source:
        case Skill():
            return source
        case SkillDirectory(path):
            return SkillDirectory(_absolute(path))
        case _:
            return _absolute(Path(source))


def _absolute(path: Path) -> Path:
    try:
        return path.expanduser().absolute()
    except RuntimeError as error:
        raise ConfigError(f"Invalid skill source {path}: {error}") from error
