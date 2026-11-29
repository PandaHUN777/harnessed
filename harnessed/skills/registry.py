import asyncio
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import chain
from typing import Protocol
from xml.sax.saxutils import escape, quoteattr

from harnessed.kernel import (
    PluginHandle,
    PluginLike,
    PluginScope,
    RegistrationState,
    Scope,
)
from harnessed.prompts import Instructions, SystemPrompt, SystemPromptStore
from harnessed.prompts.values import PromptComposition, PromptContribution

from .contribution import SkillContribution, check_unique
from .values import SkillEntry


class SkillCatalog(Protocol):
    """The inspectable skills of the current session."""

    @property
    def entries(self) -> tuple[SkillEntry, ...]:
        """The skills of every active plugin, including source and shadow information."""
        ...


class SkillContributor(Protocol):
    """A plugin recipe whose skills join the sessions it is mounted in."""

    def skill_contribution(self) -> SkillContribution | None:
        """Collect the recipe's skill sources without reading them."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class _RecipeSkills:
    recipe: object
    entries: tuple[SkillEntry, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Registered:
    skills: _RecipeSkills
    registration: RegistrationState


class SkillRegistry:
    """Own a session's skills for the lifetime of the plugins contributing them.

    ``configured`` contributions are read once and join the agent's fixed system
    prompt. Skills of a plugin mounted later add a section of their own. The
    ``tools`` plugin is mounted while at least one skill is registered in a started session.
    """

    def __init__(
        self,
        scope: Scope,
        *,
        tools: PluginLike,
        configured: Iterable[SkillContribution] = (),
    ) -> None:
        self._scope = scope
        self._tools = tools
        self._contributions = tuple(configured)
        self._configured: tuple[_RecipeSkills, ...] | None = None
        self._registered: list[_Registered] = []
        self._mounted: PluginHandle | None = None
        self._started = False
        self._mounting = asyncio.Lock()

    @property
    def entries(self) -> tuple[SkillEntry, ...]:
        return tuple(
            entry
            for registered in self._registered
            if registered.registration.active
            for entry in registered.skills.entries
        )

    async def start(self) -> None:
        """Mount the tools for skills registered before the session services existed."""
        self._started = True
        if self._registered:
            await self._mount_tools()

    async def activate(self, recipe: SkillContributor, *, owner: Scope) -> None:
        """Publish the recipe's skills until ``owner`` closes."""
        configured = await self._read_configured()
        skills = next((item for item in configured if item.recipe is recipe), None)
        mounted_later = skills is None
        if skills is None:
            contribution = recipe.skill_contribution()
            entries = () if contribution is None else await contribution.discover()
            skills = _RecipeSkills(recipe, entries)
        if not skills.entries:
            return
        owner.register(self._installation(skills))
        await self._mount_tools()
        if mounted_later:
            text = await _section(skills.entries, owner)
            owner[SystemPromptStore].section(text, owner=owner)

    async def render_configured(self) -> str:
        """Render the catalog of the configured plugins for the fixed system prompt."""
        configured = await self._read_configured()
        return _catalog(tuple(chain.from_iterable(item.entries for item in configured)))

    async def _read_configured(self) -> tuple[_RecipeSkills, ...]:
        if self._configured is None:
            configured: list[_RecipeSkills] = []
            for contribution in self._contributions:
                entries = await contribution.discover()
                configured.append(_RecipeSkills(contribution.recipe, entries))
            check_unique(chain.from_iterable(item.entries for item in configured))
            self._configured = tuple(configured)
        return self._configured

    def _installation(
        self, skills: _RecipeSkills
    ) -> Callable[[RegistrationState], Callable[[], object]]:
        def install(registration: RegistrationState) -> Callable[[], object]:
            # A configured plugin keeps its names while it waits for its dependencies.
            others = [item for item in self._configured or () if item is not skills]
            others.extend(registered.skills for registered in self._registered)
            distinct = dict.fromkeys(others)
            check_unique(chain(*(item.entries for item in distinct), skills.entries))
            registered = _Registered(skills, registration)
            self._registered.append(registered)

            async def remove() -> None:
                self._registered.remove(registered)
                await self._unmount_tools()

            return remove

        return install

    async def _mount_tools(self) -> None:
        async with self._mounting:
            if self._started and self._mounted is None:
                self._mounted = await self._scope.plugin(self._tools)

    async def _unmount_tools(self) -> None:
        async with self._mounting:
            if self._mounted is not None and not self._registered:
                handle, self._mounted = self._mounted, None
                await handle.aclose()


def skill_prompt(configured: Iterable[SkillContribution]) -> PromptContribution:
    """Contribute the configured plugins' catalog to an agent's system prompt."""
    sources = [str(contribution) for contribution in configured]
    section = Instructions.from_factory(
        factory=_render_configured,
        title="Skills",
        description=f"Skills: {'; '.join(sources)}; read at session startup",
    )
    return PromptContribution("skills", lambda: SystemPrompt(section))


async def _render_configured(scope: PluginScope) -> str:
    return await scope[SkillRegistry].render_configured()


async def _section(entries: tuple[SkillEntry, ...], scope: Scope) -> str:
    """Render a later mount's skills in the session's prompt format."""
    instructions = Instructions(title="Skills", text=_catalog(entries))
    document = SystemPrompt(instructions, format=scope[SystemPromptStore].format)
    composition = PromptComposition(document)
    return await composition.render()


def _catalog(entries: tuple[SkillEntry, ...]) -> str:
    if not entries:
        return ""
    items = [
        f"<skill name={quoteattr(entry.info.name)}>{escape(entry.info.description)}</skill>"
        for entry in entries
    ]
    return (
        "Skills provide task-specific instructions. Before starting a matching task, "
        "call load_skill with its name and follow the instructions.\n\n<skills>\n"
        + "\n".join(items)
        + "\n</skills>"
    )
