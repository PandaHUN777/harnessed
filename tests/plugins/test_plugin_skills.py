import asyncio
import json
from pathlib import Path

import pytest

from harnessed import (
    Agent,
    AgentLoop,
    Approvals,
    Harness,
    Plugin,
    PluginConfig,
    Skill,
    SkillTools,
    SystemPrompt,
    needs,
    tool,
)
from harnessed.errors import ConfigError, PluginConflict, ToolNameConflict
from harnessed.models import ToolCall, ToolStatus
from harnessed.plugins import Skills
from harnessed.prompts import PromptFormat
from harnessed.skills import SkillCatalog, SkillDirectory
from harnessed.testing import ScriptedModel, call, mount_plugin
from harnessed.tools import ToolAvailability, ToolRegistry

SCENES = Skill(
    name="hue-scenes", description="Set the lights to a scene.", instructions="Dim before color."
)
PAIRING = Skill(
    name="hue-pairing", description="Pair a Hue bridge.", instructions="Press the link button."
)


class Hue(Plugin):
    def instructions(self) -> SystemPrompt:
        return SystemPrompt("Use exact light names.")

    def skills(self):
        return [SCENES, PAIRING]

    @tool
    async def set_light(self, name: str) -> str:
        """Switch a light."""
        return name


class HueScenes(Plugin):
    def skills(self):
        return [SCENES]


def names(session):
    return [entry.info.name for entry in session.scope[SkillCatalog].entries]


def tool_names(session):
    return {definition.name for definition in session.scope[ToolRegistry].definitions}


async def load(session, name):
    return await session.scope[ToolRegistry].execute(ToolCall("load_skill", {"name": name}))


async def test_a_listed_plugin_brings_its_skills_without_further_configuration():
    model = ScriptedModel([call("load_skill", name="hue-scenes"), "done"])
    agent = Agent(model=model, instructions="Fixed rules.", plugins=[Hue()])
    async with agent.session() as session:
        prompt = await session.prompt.render()
        assert "Set the lights to a scene." in prompt and "Dim before color." not in prompt
        assert tool_names(session) == {"set_light", "load_skill", "read_skill_file"}
        result = await session.run("Movie night")
        assert json.loads(result.tool_calls[0][1].text)["instructions"] == "Dim before color."
    assert "Hue: hue-scenes; hue-pairing" in str(agent.prompt)


async def test_a_harness_lists_the_skill_tools_next_to_the_plugins_that_bring_skills():
    model = ScriptedModel([call("load_skill", name="hue-scenes"), "done"])
    harness = Harness(model, AgentLoop(), SkillTools(), Hue())
    assert harness.describe().plugins[-2].slot == "skill_tools"
    async with harness.session() as session:
        assert tool_names(session) == {"set_light", "load_skill", "read_skill_file"}
        result = await session.run("Movie night")
    assert json.loads(result.tool_calls[0][1].text)["instructions"] == "Dim before color."


async def test_a_harness_rejects_skills_that_no_tool_could_load():
    with pytest.raises(ConfigError, match=r"Hue, HueScenes bring skills, but no SkillTools\(\)"):
        Harness(ScriptedModel([]), AgentLoop(), Hue(), HueScenes().without_skills("hue-scenes"))
    harness = Harness(ScriptedModel([]), AgentLoop(), Hue().without_skills(), Skills())
    async with harness.session() as session:
        assert names(session) == [] and tool_names(session) == {"set_light"}
    with pytest.raises(PluginConflict, match="skill_tools"):
        Agent(plugins=[SkillTools()])


async def test_a_runtime_mount_with_skills_needs_the_skill_tools():
    async with Harness(ScriptedModel([]), AgentLoop()).session() as session:
        before = await session.prompt.render()
        with pytest.raises(ConfigError, match="Hue brings skills, but this session has no"):
            await session.mount(Hue())
        assert names(session) == [] and tool_names(session) == set()
        assert await session.prompt.render() == before
        async with session.mount(Hue().without_skills()):
            assert tool_names(session) == {"set_light"}
        async with session.mount(SkillTools()), session.mount(Hue()):
            assert (await load(session, "hue-scenes")).status is ToolStatus.OK
        with pytest.raises(ConfigError, match="this session has no SkillTools"):
            await session.mount(Hue())


async def test_skills_of_several_plugins_share_one_catalog_naming_their_plugin():
    own = Skill(name="notes", description="Write notes.", instructions="Be concise.")
    async with Agent(model=ScriptedModel([]), plugins=[Skills(own), Hue()]).session() as session:
        entries = session.scope[SkillCatalog].entries
        assert [(entry.plugin, entry.info.name) for entry in entries] == [
            ("Skills", "notes"),
            ("Hue", "hue-scenes"),
            ("Hue", "hue-pairing"),
        ]
        prompt = await session.prompt.render()
        assert prompt.count("<skills>") == 1


async def test_skills_can_depend_on_the_plugin_configuration():
    class LightConfig(PluginConfig):
        pairing: bool

    class ConfiguredHue(Plugin[LightConfig]):
        def skills(self):
            return [SCENES, PAIRING] if self.config.pairing else [SCENES]

    plugin = ConfiguredHue(config=LightConfig(pairing=False))
    async with Agent(model=ScriptedModel([]), plugins=[plugin]).session() as session:
        assert names(session) == ["hue-scenes"]


async def test_a_session_without_skills_can_configure_approval_for_the_reader():
    model = ScriptedModel(
        [call(SkillTools.read_skill_file, name="hue-scenes", path="notes.md"), "done"]
    )
    agent = Agent(model=model, approvals=Approvals(deny=[SkillTools.read_skill_file]))
    async with agent.session() as session:
        assert tool_names(session) == set()
        assert session.scope[SkillCatalog].entries == ()
        reader = session.tools.explain(SkillTools.read_skill_file)
        assert reader.availability is ToolAvailability.DISABLED
        async with session.mount(HueScenes()):
            result = await session.run("Read the scene notes")
            assert result.tool_calls[0][1].text == "Denied by policy"


async def test_without_skills_excludes_named_or_all_skills():
    recipe = Hue()
    named = recipe.without_skills("hue-pairing")
    async with Agent(model=ScriptedModel([]), plugins=[named]).session() as session:
        assert names(session) == ["hue-scenes"]
        assert "Pair a Hue bridge." not in await session.prompt.render()
    none = recipe.without_skills()
    async with Agent(model=ScriptedModel([]), plugins=[none]).session() as session:
        assert names(session) == [] and tool_names(session) == {"set_light"}
    async with Agent(model=ScriptedModel([]), plugins=[recipe]).session() as session:
        assert names(session) == ["hue-scenes", "hue-pairing"]


async def test_excluding_an_unknown_skill_fails_at_session_open():
    agent = Agent(model=ScriptedModel([]), plugins=[Hue().without_skills("hue-scene")])
    with pytest.raises(ConfigError, match="Hue does not have: hue-scene"):
        async with agent.session():
            pass


async def test_two_plugins_cannot_contribute_the_same_skill_name():
    agent = Agent(model=ScriptedModel([]), plugins=[Hue(), HueScenes()])
    with pytest.raises(PluginConflict, match="contributed by both Hue and HueScenes"):
        async with agent.session():
            pass


async def test_an_application_replaces_a_plugin_skill_by_excluding_it():
    own = Skill(name="hue-scenes", description="House scenes.", instructions="House rules.")
    plugins = [Hue().without_skills("hue-scenes"), Skills(own)]
    async with Agent(model=ScriptedModel([]), plugins=plugins).session() as session:
        result = await load(session, "hue-scenes")
        assert json.loads(result.text)["instructions"] == "House rules."


async def test_several_skills_plugins_can_be_listed():
    plugins = [Skills(SCENES), Skills(PAIRING)]
    async with Agent(model=ScriptedModel([]), plugins=plugins).session() as session:
        assert names(session) == ["hue-scenes", "hue-pairing"]


@pytest.mark.parametrize("source", [Path("skills"), Skill.from_dir("skills/hue-scenes")])
def test_plugin_folders_must_be_absolute(source):
    class Relative(Plugin):
        def skills(self):
            return [source]

    with pytest.raises(ConfigError, match=r"Relative\.skills\(\) paths must be absolute"):
        Agent(model=ScriptedModel([]), plugins=[Relative()])


def test_unsupported_skill_sources_name_the_plugin():
    class Invalid(Plugin):
        def skills(self):
            return ["skills"]

    with pytest.raises(ConfigError, match=r"Invalid\.skills\(\) must contain"):
        Agent(model=ScriptedModel([]), plugins=[Invalid()])


async def test_relative_application_folders_resolve_from_the_working_directory(
    tmp_path, monkeypatch
):
    root = tmp_path / "skills" / "hue-scenes"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text(
        "---\nname: hue-scenes\ndescription: Scenes.\n---\nDim first.", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    async with Agent(model=ScriptedModel([]), plugins=[Skills("./skills")]).session() as session:
        (entry,) = session.scope[SkillCatalog].entries
        assert entry.directory == root.resolve()


async def test_plugin_folders_are_read_at_session_open_with_their_resources(tmp_path):
    class Packaged(Plugin):
        def skills(self):
            return [SkillDirectory(tmp_path / "hue-scenes")]

    agent = Agent(model=ScriptedModel([]), plugins=[Packaged()])
    root = tmp_path / "hue-scenes"
    root.mkdir()
    (root / "SKILL.md").write_text(
        "---\nname: hue-scenes\ndescription: Scenes.\n---\nRead colors.md.", encoding="utf-8"
    )
    (root / "colors.md").write_text("Warm white.", encoding="utf-8")
    async with agent.session() as session:
        loaded = json.loads((await load(session, "hue-scenes")).text)
        assert loaded["files"] == ["SKILL.md", "colors.md"]
        resource = await session.scope[ToolRegistry].execute(
            ToolCall("read_skill_file", {"name": "hue-scenes", "path": "colors.md"})
        )
        assert resource.text == "Warm white."


@pytest.mark.parametrize("format", list(PromptFormat))
async def test_a_runtime_mount_adds_and_removes_its_skills(format):
    instructions = SystemPrompt("Fixed rules.", format=format)
    async with Agent(model=ScriptedModel([]), instructions=instructions).session() as session:
        before = await session.prompt.render()
        async with session.mount(Hue()):
            prompt = await session.prompt.render()
            assert prompt.startswith(before) and "Set the lights to a scene." in prompt
            assert ("## Skills" in prompt) is (format is PromptFormat.MARKDOWN)
            assert ('<section title="Skills">' in prompt) is (format is PromptFormat.XML)
            assert (await load(session, "hue-scenes")).status is ToolStatus.OK
        assert await session.prompt.render() == before
        assert names(session) == [] and tool_names(session) == set()


async def test_skill_tools_stay_visible_until_the_last_contributing_mount_is_closed():
    async with Agent(model=ScriptedModel([])).session() as session:
        first = await session.mount(Skills(SCENES))
        second = await session.mount(Skills(PAIRING))
        await first.aclose()
        assert names(session) == ["hue-pairing"]
        assert (await load(session, "hue-pairing")).status is ToolStatus.OK
        assert (await load(session, "hue-scenes")).status is ToolStatus.ERROR
        await second.aclose()
        assert tool_names(session) == set()
        async with session.mount(Hue()):
            assert (await load(session, "hue-scenes")).status is ToolStatus.OK


async def test_concurrent_mounts_share_the_skill_tools():
    async with Agent(model=ScriptedModel([])).session() as session, asyncio.timeout(10):
        handles = await asyncio.gather(
            session.mount(Skills(SCENES)), session.mount(Skills(PAIRING))
        )
        assert set(names(session)) == {"hue-scenes", "hue-pairing"}
        assert tool_names(session) == {"load_skill", "read_skill_file"}
        await asyncio.gather(*(handle.aclose() for handle in handles))
        assert names(session) == [] and tool_names(session) == set()


async def test_a_conflicting_runtime_mount_leaves_nothing_behind():
    async with Agent(model=ScriptedModel([]), plugins=[Skills(SCENES)]).session() as session:
        before = await session.prompt.render()
        with pytest.raises(PluginConflict, match="both Skills and Hue"):
            await session.mount(Hue())
        assert names(session) == ["hue-scenes"]
        assert tool_names(session) == {"load_skill", "read_skill_file"}
        assert await session.prompt.render() == before


async def test_session_skill_tool_names_are_reserved_without_any_skill_sources():
    class Loader(Plugin):
        @tool
        async def load_skill(self) -> str:
            """Load something else."""
            return "other"

    agent = Agent(model=ScriptedModel([]), plugins=[Loader()])
    with pytest.raises(ToolNameConflict, match="already registered by Loader"):
        async with agent.session():
            pass
    async with Agent(model=ScriptedModel([])).session() as session:
        with pytest.raises(ToolNameConflict, match="already registered by SkillTools"):
            await session.mount(Loader())
        assert names(session) == [] and tool_names(session) == set()


async def test_skills_follow_their_plugin_through_a_dependency_restart():
    class Bridge:
        pass

    class BridgeHue(Plugin):
        bridge = needs(Bridge)

        def skills(self):
            return [SCENES]

    agent = Agent(model=ScriptedModel([]), plugins=[BridgeHue()], plugin_validation="warn")
    with pytest.warns(UserWarning):
        manager = agent.session()
        session = await manager.__aenter__()
    try:
        fixed = await session.prompt.render()
        assert "Set the lights to a scene." in fixed
        assert names(session) == [] and tool_names(session) == set()
        for _ in range(2):
            remove = session.scope.provide(Bridge, Bridge())
            await session.scope.settle()
            assert names(session) == ["hue-scenes"]
            assert (await load(session, "hue-scenes")).status is ToolStatus.OK
            await remove()
            await session.scope.settle()
            assert names(session) == [] and tool_names(session) == set()
        with pytest.raises(PluginConflict, match="both BridgeHue and HueScenes"):
            await session.mount(HueScenes())
        assert await session.prompt.render() == fixed
    finally:
        await manager.__aexit__(None, None, None)


async def test_a_failed_setup_publishes_no_skills():
    class Broken(HueScenes):
        async def setup(self, scope):
            raise RuntimeError("offline")

    async with Agent(model=ScriptedModel([])).session() as session:
        with pytest.raises(RuntimeError, match="offline"):
            await session.mount(Broken())
        assert names(session) == [] and tool_names(session) == set()


async def test_loaded_instructions_leave_the_request_with_their_plugin():
    def retained(request):
        return any(
            message.text.startswith("Loaded skill hue-scenes") for message in request.messages
        )

    model = ScriptedModel([call("load_skill", name="hue-scenes"), "loaded", "with", "without"])
    other = Skills(Skill(name="notes", description="Notes.", instructions="Be concise."))
    async with Agent(model=model, plugins=[other]).session() as session:
        async with session.mount(Hue()):
            await session.run("Load the scenes")
            await session.run("Next")
            assert retained(model.requests[-1])
        await session.run("Afterwards")
        assert not retained(model.requests[-1])


async def test_reopening_without_the_plugin_keeps_its_loaded_instructions_out_of_requests():
    model = ScriptedModel([call("load_skill", name="hue-scenes"), "loaded"])
    async with Agent(model=model, plugins=[Hue()]).session() as session:
        await session.run("Load the scenes")
        state = session.state()
    reopened = ScriptedModel(["again", "again"])
    async with Agent(model=reopened).session(state=state) as session:
        await session.run("Continue")
        assert all(
            not message.text.startswith("Loaded skill") for message in reopened.requests[0].messages
        )
        state = session.state()
    async with Agent(model=reopened, plugins=[Hue()]).session(state=state) as session:
        await session.run("Continue")
        assert any(
            "Dim before color." in message.text and message.text.startswith("Loaded skill")
            for message in reopened.requests[1].messages
        )


def test_the_skills_name_is_reserved_for_a_synchronous_provider():
    with pytest.raises(TypeError, match="skills\\(\\) must be a synchronous"):

        class Asynchronous(Plugin):
            async def skills(self):
                return []

    with pytest.raises(TypeError, match="skills\\(\\) must be a synchronous"):

        class Attribute(Plugin):
            skills = ()

    with pytest.raises(TypeError, match="skills\\(\\) is reserved"):

        class Tool(Plugin):
            @tool
            def skills(self) -> str:
                """List skills."""
                return ""


async def test_isolated_plugin_tests_need_no_skill_support():
    async with mount_plugin(Hue()) as plugin:
        assert await plugin.set_light("Desk") == "Desk"
