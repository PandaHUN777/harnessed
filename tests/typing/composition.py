from typing import assert_type

from harnessed import Agent, AgentLoop, ContextStrategy, Harness, Loop, Plugin
from harnessed.runtime.composition import CompositionDescription, PluginDescription
from harnessed.testing import ScriptedModel


class OptionalFeature(Plugin):
    pass


class Configured(Plugin):
    pass


optional = [OptionalFeature()]
configured: list[Plugin] = [Configured()]
agent = Agent(
    plugins=[OptionalFeature(), (optional, [configured])],
    loop=AgentLoop(max_steps=6),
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
Agent(loop=AgentLoop())

harness = Harness(ScriptedModel([]), AgentLoop(), OptionalFeature(), (optional, [configured]))
assert_type(harness.plugins, tuple[Plugin, ...])
assert_type(harness.describe(), CompositionDescription)
assert_type(agent.describe().loop, str | None)
Harness(AgentLoop(), False)  # ty: ignore[invalid-argument-type]
Harness(AgentLoop(), iter(configured))  # ty: ignore[invalid-argument-type]
