from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, TypedDict

from pydantic import Field

from harnessed.events.turn import FinalStepPolicy
from harnessed.models import GenerationSettings, TokenLimitBehavior
from harnessed.tools import ErrorFormatter

from .attachments import Attachment
from .plugin import PluginConfig


class RunOptions(TypedDict, total=False):
    """Per-turn inputs shared by Agent.run and Session.run/stream."""

    attachments: Iterable[Attachment]
    settings: GenerationSettings | None
    max_steps: int | None
    token_budget: int | None


class AgentLoopConfig(PluginConfig):
    """Validated loop settings; the single source of their defaults."""

    max_steps: Annotated[int, Field(ge=1)] = 32
    tool_timeout_seconds: Annotated[float, Field(gt=0)] = 30.0
    max_parallel_tools: Annotated[int, Field(ge=1)] = 4
    on_max_tokens: TokenLimitBehavior = TokenLimitBehavior.ACCEPT
    output_retries: Annotated[int, Field(ge=0)] = 2
    final_step: FinalStepPolicy = FinalStepPolicy.NONE


_LOOP_DEFAULTS = AgentLoopConfig()


@dataclass(frozen=True, slots=True, kw_only=True)
class StepSettings:
    """How the steps of a loop run tools and correct structured output.

    The defaults are those of ``AgentLoop``.
    """

    tool_timeout_seconds: float = _LOOP_DEFAULTS.tool_timeout_seconds
    max_parallel_tools: int = _LOOP_DEFAULTS.max_parallel_tools
    on_max_tokens: TokenLimitBehavior = _LOOP_DEFAULTS.on_max_tokens
    output_retries: int = _LOOP_DEFAULTS.output_retries
    error_formatter: ErrorFormatter | None = None
