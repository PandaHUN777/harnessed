from typing import assert_type

from harnessed import (
    Agent,
    AgentBinder,
    ContextStrategy,
    Harness,
    Host,
    Loop,
    Plugin,
    ReActLoop,
    RunResult,
    SessionRunner,
    StepLimit,
)
from harnessed.runtime.composition import CompositionDescription, PluginDescription
from harnessed.testing import ScriptedModel


class OptionalFeature(Plugin):
    pass


class Configured(Plugin):
    pass


optional = [OptionalFeature()]
configured: list[Plugin] = [Configured()]
agent = Agent(
    plugins=[OptionalFeature(), (optional, [configured]), StepLimit(max_steps=6)],
)
assert_type(agent.plugins, tuple[Plugin, ...])
assert_type(agent.loop, Loop)
assert_type(agent.context, ContextStrategy)
assert_type(agent.describe(), CompositionDescription)
assert_type(agent.describe().plugins, tuple[PluginDescription, ...])
assert_type(agent.describe().plugins[0].slot, str | None)
Agent(plugins=[False])  # ty: ignore[invalid-argument-type]
Agent(plugins=[(None,)])  # ty: ignore[invalid-argument-type]
Agent(plugins=[iter(configured)])  # ty: ignore[invalid-argument-type]
Agent(loop=OptionalFeature())  # ty: ignore[invalid-argument-type]
Agent(loop=ReActLoop())

harness = Harness(ScriptedModel([]), ReActLoop(), OptionalFeature(), (optional, [configured]))
assert_type(harness.plugins, tuple[Plugin, ...])
assert_type(harness.describe(), CompositionDescription)
assert_type(agent.describe().loop, str | None)
Harness(ReActLoop(), False)  # ty: ignore[invalid-argument-type]
Harness(ReActLoop(), iter(configured))  # ty: ignore[invalid-argument-type]


async def hosted(host: Host, binder: AgentBinder) -> None:
    runner = host.bind(agent)
    assert_type(runner, SessionRunner)
    assert_type(binder.bind(harness), SessionRunner)
    assert_type(host[AgentBinder], AgentBinder)
    assert_type(await runner.run("work", output=int), RunResult[int])
