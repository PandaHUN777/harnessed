from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from harnessed.errors import ConfigError, PluginConflict
from harnessed.kernel import run_sync

from .files import read_skill, require_yaml, skill_directory
from .values import Skill, SkillDirectory, SkillEntry, SkillSource


@dataclass(frozen=True, slots=True, eq=False)
class SkillContribution:
    """The skill sources one plugin recipe brings into a session."""

    recipe: object
    plugin: str
    sources: tuple[SkillSource, ...]
    excluded: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for source in self.sources:
            match source:
                case Skill():
                    continue
                case SkillDirectory(path) | (Path() as path):
                    self._check_path(path)
                case _:
                    raise ConfigError(
                        f"{self.plugin}.skills() must contain Skill values, "
                        "Skill.from_dir(...) or folder Paths"
                    )

    def __str__(self) -> str:
        labels = [_label(source) for source in self.sources]
        return f"{self.plugin}: {'; '.join(labels)}"

    async def discover(self) -> tuple[SkillEntry, ...]:
        """Read the selected skills' metadata; earlier sources win within the plugin."""
        try:
            entries = await run_sync(self._read)
        except ConfigError:
            raise
        except (OSError, ValueError, RuntimeError) as error:
            raise ConfigError(f"Cannot read the skills of {self}: {error}") from error
        unknown = self.excluded - entries.keys()
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ConfigError(f"without_skills() names skills {self.plugin} does not have: {names}")
        return tuple(entry for name, entry in entries.items() if name not in self.excluded)

    def _check_path(self, path: Path) -> None:
        # A relative path would depend on the application's working directory.
        if not path.is_absolute():
            raise ConfigError(
                f"{self.plugin}.skills() paths must be absolute, for example "
                f"Path(__file__).parent / 'skills'; got {path}"
            )
        require_yaml()

    def _read(self) -> dict[str, SkillEntry]:
        entries: dict[str, SkillEntry] = {}
        for source in self.sources:
            for entry in _source_entries(source, self.plugin):
                name = entry.info.name
                prior = entries.get(name)
                entries[name] = entry if prior is None else _shadowed(prior, entry)
        return entries


def check_unique(entries: Iterable[SkillEntry]) -> None:
    """Reject skills that share a name; nothing is replaced implicitly between plugins."""
    claimed: dict[str, str] = {}
    for entry in entries:
        name = entry.info.name
        if name in claimed:
            raise PluginConflict(
                f"Skill {name!r} is contributed by both {claimed[name]} and {entry.plugin}; "
                f"exclude one with without_skills({name!r})"
            )
        claimed[name] = entry.plugin


def _label(source: SkillSource) -> str:
    match source:
        case Skill():
            return source.name
        case SkillDirectory(path) | (Path() as path):
            return str(path)


def _shadowed(prior: SkillEntry, later: SkillEntry) -> SkillEntry:
    origin = "inline" if later.directory is None else str(later.directory)
    return SkillEntry(
        prior.info,
        prior.plugin,
        directory=prior.directory,
        inline=prior.inline,
        shadows=(*prior.shadows, origin),
    )


def _source_entries(source: SkillSource, plugin: str) -> list[SkillEntry]:
    match source:
        case Skill():
            return [SkillEntry(source, plugin, inline=source)]
        case SkillDirectory(path):
            root = skill_directory(path)
            info, _ = read_skill(root)
            return [SkillEntry(info, plugin, directory=root)]
        case Path():
            return _folder_entries(source, plugin)


def _folder_entries(folder: Path, plugin: str) -> list[SkillEntry]:
    root = skill_directory(folder)
    entries: list[SkillEntry] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        resolved = child.resolve()
        if not resolved.is_relative_to(root):
            raise ConfigError(f"Skill source escapes its configured directory: {child}")
        declaration = child / "SKILL.md"
        if declaration.exists() or declaration.is_symlink():
            info, _ = read_skill(resolved)
            entries.append(SkillEntry(info, plugin, directory=resolved))
    return entries
