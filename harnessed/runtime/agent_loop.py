from harnessed.errors import OutputTokenLimit
from harnessed.events import (
    AssistantMessageEvent,
    OutputValidatedEvent,
    OutputValidationFailedEvent,
    StepOutcome,
    TurnOutcome,
)
from harnessed.events.turn import FinalStepPolicy
from harnessed.models import StopReason, TokenLimitBehavior
from harnessed.sessions.turns import Step
from harnessed.tools import ErrorFormatter

from .loop import ActiveTurn, Loop
from .options import AgentLoopConfig, StepSettings

_DEFAULTS = AgentLoopConfig()


class AgentLoop(Loop[AgentLoopConfig]):
    """The built-in ReAct loop: steps, tool execution and output retries.

    It repeats model steps until the model answers without calling a tool, a
    limit is reached or a plugin continues the turn. Every default is visible
    in this signature. ``Agent(loop=...)`` places it for you.
    """

    def __init__(
        self,
        *,
        max_steps: int = _DEFAULTS.max_steps,
        tool_timeout_seconds: float = _DEFAULTS.tool_timeout_seconds,
        max_parallel_tools: int = _DEFAULTS.max_parallel_tools,
        on_max_tokens: TokenLimitBehavior = _DEFAULTS.on_max_tokens,
        output_retries: int = _DEFAULTS.output_retries,
        final_step: FinalStepPolicy = _DEFAULTS.final_step,
        error_formatter: ErrorFormatter | None = None,
    ) -> None:
        super().__init__(
            config=AgentLoopConfig(
                max_steps=max_steps,
                tool_timeout_seconds=tool_timeout_seconds,
                max_parallel_tools=max_parallel_tools,
                on_max_tokens=on_max_tokens,
                output_retries=output_retries,
                final_step=final_step,
            )
        )
        self.error_formatter = error_formatter

    def __repr__(self) -> str:
        fields = ", ".join(f"{name}={value!r}" for name, value in self.config)
        return f"AgentLoop({fields})"

    @property
    def max_steps(self) -> int:
        return self.config.max_steps

    @property
    def step_settings(self) -> StepSettings:
        return StepSettings(
            tool_timeout_seconds=self.config.tool_timeout_seconds,
            max_parallel_tools=self.config.max_parallel_tools,
            on_max_tokens=self.config.on_max_tokens,
            output_retries=self.config.output_retries,
            error_formatter=self.error_formatter,
        )

    async def run_turn(self, turn: ActiveTurn) -> None:
        start = await turn.start(max_steps=self.config.max_steps, final_step=self.config.final_step)
        if await self._ends_continued(turn):
            return
        budget = start.limits.token_budget
        while (progress := turn.progress).step <= progress.max_steps:
            if budget is not None and turn.spent_tokens >= budget:
                await turn.end(TurnOutcome.TOKEN_BUDGET)
                return
            step = await turn.step()
            if step is None:
                return
            if progress.is_final_step:
                await turn.end(TurnOutcome.MAX_STEPS)
                return
            if not await self._continues(turn, step):
                await turn.end()
                return
        await turn.end(TurnOutcome.MAX_STEPS)

    async def _ends_continued(self, turn: ActiveTurn) -> bool:
        """End a continued turn whose last step already exhausted or finished it."""
        steps = turn.steps
        if not steps:
            return False
        progress = turn.progress
        if (
            progress.final_step is FinalStepPolicy.SUMMARIZE
            and steps[-1].number >= progress.max_steps
        ):
            await turn.end(TurnOutcome.MAX_STEPS)
            return True
        if not await self._continues(turn, steps[-1]):
            await turn.end()
            return True
        return False

    async def _continues(self, turn: ActiveTurn, step: Step) -> bool:
        if step.reason == StepOutcome.CONTEXT_LIMIT:
            return True
        response = next(
            (event for event in reversed(step.events) if isinstance(event, AssistantMessageEvent)),
            None,
        )
        if response is not None and response.stop_reason == StopReason.MAX_TOKENS:
            if self.config.on_max_tokens == TokenLimitBehavior.FAIL:
                raise OutputTokenLimit("The model reached its output token limit")
            if self.config.on_max_tokens == TokenLimitBehavior.CONTINUE:
                return True
        verdicts = [
            e
            for e in step.events
            if isinstance(e, OutputValidatedEvent | OutputValidationFailedEvent)
        ]
        output_calls = {e.call_id for e in verdicts}
        invalid = any(isinstance(e, OutputValidationFailedEvent) for e in verdicts)
        if (
            step.reason == StepOutcome.INTERRUPTED
            or response is None
            or invalid
            or any(call.id not in output_calls for call in response.message.tool_calls)
        ):
            return True
        stops = await turn.may_stop()
        return not stops
