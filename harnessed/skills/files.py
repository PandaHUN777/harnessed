import os
from pathlib import Path, PureWindowsPath
from typing import ClassVar, override
from unicodedata import normalize

from harnessed.errors import ConfigError

from .values import SkillInfo


def read_skill(root: Path, *, body: bool = False) -> tuple[SkillInfo, str | None]:
    path = root / "SKILL.md"
    try:
        path = _inside(root, "SKILL.md")
        with path.open(encoding="utf-8", newline="") as stream:
            if stream.readline().lstrip("\ufeff").strip() != "---":
                raise ValueError("SKILL.md must begin with YAML frontmatter")
            header = []
            for line in stream:
                if line.rstrip("\r\n \t") == "---":
                    break
                header.append(line)
            else:
                raise ValueError("Skill frontmatter has no closing --- delimiter")
            data = _metadata("".join(header))
            name, description = data.pop("name", None), data.pop("description", None)
            compatibility = data.get("compatibility")
            if "compatibility" in data and (
                not isinstance(compatibility, str) or not 1 <= len(compatibility) <= 500
            ):
                raise ValueError("compatibility must contain 1-500 characters")
            metadata = data.get("metadata")
            if "metadata" in data and (
                not isinstance(metadata, dict)
                or any(
                    not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
                )
            ):
                raise ValueError("metadata must map string keys to string values")
            for field in ("license", "allowed-tools"):
                if field in data and not isinstance(data[field], str):
                    raise ValueError(f"{field} must be a string")
            info = SkillInfo(name=name, description=description, metadata=data)
            if info.name != normalize("NFKC", root.name):
                raise ValueError("Skill name must match its directory name")
            return info, stream.read() if body else None
    except Exception as error:
        if isinstance(error, ConfigError):
            raise
        raise ConfigError(f"Invalid skill at {path}: {error}") from error


def skill_directory(path: Path) -> Path:
    try:
        root = path.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("Source is not a directory")
        return root
    except (OSError, ValueError, RuntimeError) as error:
        raise ConfigError(f"Invalid skill source {path}: {error}") from error


def skill_files(root: Path) -> list[str]:
    result = []
    for directory, children, names in os.walk(root, followlinks=False):
        children[:] = [
            name
            for name in children
            if not (path := Path(directory) / name).is_symlink() and not path.is_junction()
        ]
        for name in sorted(names):
            relative = (Path(directory) / name).relative_to(root).as_posix()
            try:
                _inside(root, relative)
            except (OSError, ValueError):
                continue
            result.append(relative)
    return sorted(result)


def read_resource(root: Path, path: str) -> str:
    with _inside(root, path).open(encoding="utf-8", newline="") as stream:
        return stream.read()


def require_yaml():
    try:
        import yaml
    except ImportError as error:
        raise ConfigError("Install skill folder support: uv add 'harnessed[skills]'") from error
    return yaml


def _metadata(text: str) -> dict:
    yaml = require_yaml()

    class UniqueLoader(yaml.SafeLoader):
        # Skill frontmatter scalars are strings, including names such as `on` and `123`.
        # Keep this local so ordinary SafeLoader users retain their YAML type resolution.
        yaml_implicit_resolvers: ClassVar[dict[str, list[object]]] = {}

        @override
        def construct_mapping(self, node, deep=False):
            self.flatten_mapping(node)
            result = {}
            for key, value in node.value:
                name = self.construct_object(key, deep=deep)
                if name in result:
                    raise ValueError(f"Duplicate frontmatter key: {name}")
                result[name] = self.construct_object(value, deep=deep)
            return result

    value = yaml.load(text, Loader=UniqueLoader)
    if not isinstance(value, dict):
        raise ValueError("Skill frontmatter must be a mapping")
    return value


def _inside(root: Path, relative: str) -> Path:
    if (
        not relative
        or Path(relative).is_absolute()
        or PureWindowsPath(relative).drive
        or PureWindowsPath(relative).root
        or ".." in relative.replace("\\", "/").split("/")
    ):
        raise ValueError("Skill file paths must stay inside their skill directory")
    if root.resolve() != root:
        raise ValueError("The skill directory changed its resolved location")
    path = (root / relative.replace("\\", "/")).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Skill file paths must name regular files inside their skill directory")
    return path
