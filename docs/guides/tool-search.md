# Tool search

Every tool an agent can call is normally sent to the model with its full schema
on every request. With a few dozen tools that is fine. With several MCP servers
the definitions take a growing share of the context, and the model chooses worse
among many similar tools.

Tool search sends a tool's schema only once the model asks for it, without
breaking the provider's prompt cache. Mark the tools that may wait as deferred
and add `ToolSearch`:

```python
from harnessed import Agent, Plugin, tool
from harnessed.plugins import ToolSearch


class Weather(Plugin):
    @tool(deferred=True)
    async def weather_forecast(self, latitude: float, longitude: float) -> str:
        """Forecast the weather for a location."""
        ...


agent = Agent(model=model, plugins=[Weather(), ToolSearch()])
```

The model sees an ordinary `search_tools` tool. It calls it with a list of
queries and receives the matching tool names with their descriptions. From the
next step on it can call those tools.

## Why the prompt cache survives

`tools` is the first section of a model request, so changing it in the middle of
a conversation invalidates the cached prefix for everything after it. Hiding a
tool with `@tool(enabled=...)` or filtering `ModelRequest.tools` in a
`PrepareRequest` hook does exactly that. `enabled` also answers a different
question: whether a tool may run at all.

Tool search instead keeps the declaration of the tools fixed and records each
discovery in the history:

- Deferred tools are in `tools` from the first request, marked with the
  provider's deferral flag. The provider knows them, the model does not see
  their schemas yet.
- The `search_tools` result names the tools it found. The adapter sends it as
  the provider's reveal: `tool_reference` blocks on Anthropic and a
  `tool_search_output` item on OpenAI Responses. The prefix before it does not
  change.
- Which tools are revealed follows from those results in the request's messages,
  not from mutable state. A reopened session reveals the same tools.

Providers without native tool search receive a revealed tool as an ordinary
`tools` entry. That costs one cache miss per discovery, and the list stays the
same until the next one.

## Deferring tools

`@tool(deferred=True)` and `ToolSpec(deferred=True)` mark one tool.
`MCP(..., deferred=True)`, `MCP.http(..., deferred=True)` and
`MCP.stdio(..., deferred=True)` mark every tool of a server, which suits large
catalogs.

`deferred` only decides whether the schema is shown up front. It does not change
whether the tool may run: `enabled`, approvals and hooks apply as before. A model
that calls a deferred tool it has not searched for runs it normally.

Without `ToolSearch` in the session, deferred tools are sent in full like any
other tool, so marking a tool never makes it unreachable.

## Replacing the search

The default search ranks deferred tools by how many query words appear in their
name or description and returns at most `max_results=5` names. Pass `search=` to
use your own ranking, for example embeddings:

```python
from collections.abc import Sequence

from harnessed.models import ToolDefinition


async def rank(queries: Sequence[str], tools: Sequence[ToolDefinition]) -> list[str]:
    """Return the names of the matching tools, most relevant first."""
    ...


ToolSearch(search=rank, max_results=10)
```

The function receives the queries and the deferred definitions visible to the
session. It may be synchronous or asynchronous; a synchronous function runs on
the event loop. Names that are not deferred tools of the session are ignored,
and at most `max_results` names are revealed.

`search_tools` is an ordinary readonly tool in the registry, so hooks, approvals,
events and tracing see its calls like any other.

## Lifetime of a reveal

A revealed tool stays revealed. There is no way to hide it again, because no
provider can withdraw a tool without invalidating the cache.

Compaction resets the reveals it summarizes. The summary replaces the search
results, so the tools found there are deferred again and the model searches
anew when it needs them. Search results kept after compaction keep their tools
revealed.

## Inspecting reveals

`ToolResult.revealed_tools` and `ToolMessage.revealed_tools` carry the names one
search result revealed. `ModelRequest.revealed_tools` lists the tools revealed in
a request, in the order of their first reveal, and `ModelRequest.tool_search`
returns the search definition when the request defers any tool. A custom
`Model` implementation reads `ToolDefinition.deferred`, `ToolDefinition.kind`
and these fields to build its provider's representation.

Stored sessions written before this field existed read with an empty
`revealed_tools`.
