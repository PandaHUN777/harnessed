from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import replace

from pydantic import BaseModel

from harnessed.events import TurnEndedEvent, TurnOutcome, TurnStartedEvent
from harnessed.events.turn import FinalStepPolicy, TurnLimits
from harnessed.kernel import Scope
from harnessed.models import GenerationSettings
from harnessed.sessions import SessionContext
from harnessed.sessions.log import SessionLog
from harnessed.sessions.turns import Step, recorded_usage
from harnessed.tracing import span

from .control import SessionControl
from .hooks import TurnProgress, TurnStopping
from .options import StepSettings
from .plugin import Plugin
from .stepper import StepRunner


class ActiveTurn:
    """The turn a loop drives: it starts the turn, runs its steps and ends it.

    Every record of the turn is written by these operations, so a turn that was
    interrupted under one loop can be repaired and continued by another.
    """

    def __init__(
        self,
        scope: Scope,
        log: SessionLog,
        control: SessionControl,
        *,
        steps: StepRunner,
        context: SessionContext,
        id: str,
    ) -> None:
        self.id = id
        self._scope = scope
        self._log = log
        self._control = control
        self._steps = steps
        self._context = context
        self._start: TurnStartedEvent | None = None
        self._progress: TurnProgress | None = None
        self._ended = False

    @property
    def ended(self) -> bool:
        """Whether the end of the turn is recorded."""
        return self._ended

    @property
    def progress(self) -> TurnProgress:
        """The number of the next step, the step limit and the final-step policy."""
        if self._progress is None:
            raise RuntimeError("Start the turn before reading its progress or running a step")
        return self._progress

    @property
    def steps(self) -> tuple[Step, ...]:
        """The steps recorded so far, including those from before an interruption."""
        turn = self._log.current_turn()
        return turn.steps

    @property
    def spent_tokens(self) -> int:
        """Input and output tokens billed so far in this turn, compaction included."""
        events = self._log.current_turn().events
        usage = recorded_usage(events)
        return usage.total_tokens

    async def start(
        self, *, max_steps: int, final_step: FinalStepPolicy = FinalStepPolicy.NONE
    ) -> TurnStartedEvent:
        """Record the start of the queued turn; a continued turn keeps its recorded start.

        ``max_steps`` and ``final_step`` are the loop's own settings. A step limit
        submitted with the input takes precedence over ``max_steps``.
        """
        if self._start is not None:
            return self._start
        previous = self._log.open_turn
        if previous is None:
            start = self._queued_start(max_steps, final_step)
            await self._log.append(start)
            next_step = 1
        else:
            start = previous.start
            next_step = len(previous.steps) + 1
        self._start = start
        self._progress = TurnProgress(
            self.id, next_step, start.limits.max_steps or max_steps, start.final_step
        )
        return start

    async def step(self) -> Step | None:
        """Run one model step with its tools and return its record.

        ``None`` means a ``PreStep`` hook rejected the input, which ended the turn.
        """
        start = self._start
        if start is None or self._ended:
            raise RuntimeError("A step needs a started turn that has not ended")
        progress = self.progress
        if progress.step > progress.max_steps:
            # The limit submitted with a run binds every loop.
            raise RuntimeError("The step limit is reached; end the turn with TurnOutcome.MAX_STEPS")
        with self._step_span(progress.step):
            ran = await self._steps.run(progress, start.settings)
        if not ran:
            self._ended = True
            return None
        self._progress = replace(progress, step=progress.step + 1)
        await self._control.checkpoint()
        return self.steps[-1]

    async def may_stop(self) -> bool:
        """Ask whether the turn may end here.

        Input steered into the turn and a plugin answering ``TurnStopping`` each
        require another step.
        """
        if self._log.has_step_wakeup:
            return False
        continuation = await self._scope.dispatch(TurnStopping(self._context))
        return not (continuation or self._log.has_step_wakeup)

    async def end(self, outcome: TurnOutcome = TurnOutcome.COMPLETED) -> None:
        """Record the outcome and remove the turn's queued input if it was rejected."""
        await self._log.append(TurnEndedEvent(self.id, outcome))
        self._ended = True

    def _queued_start(self, max_steps: int, final_step: FinalStepPolicy) -> TurnStartedEvent:
        candidates = self._log.inbox.next_turn or self._log.inbox.next_step
        first = candidates[0] if candidates else None
        limits = first.limits if first is not None else TurnLimits()
        return TurnStartedEvent(
            self.id,
            first.message.id if first is not None else None,
            first.settings if first is not None else GenerationSettings(),
            output_schema=first.output_schema if first is not None else None,
            limits=replace(limits, max_steps=limits.max_steps or max_steps),
            final_step=final_step,
        )

    @contextmanager
    def _step_span(self, step: int) -> Generator[None]:
        with span(
            "harnessed.step",
            scope=self._scope,
            session_id=self._log.id,
            turn_id=self.id,
            step=step,
        ) as current:
            try:
                yield
            finally:
                opened = self._log.open_turn
                if opened is not None and opened.id == self.id and len(opened.steps) == step:
                    current.set_attribute("step_snapshot", opened.steps[-1])


class Loop[ConfigT: BaseModel](Plugin[ConfigT], slot="loop", provides=True):
    """Decide which steps a turn runs and when it ends; fills the ``loop`` slot.

    The session reads the loop at the start of every turn, so a loop mounted
    later drives the following turns. ``AgentLoop`` is the built-in loop.
    """

    @property
    def step_settings(self) -> StepSettings:
        """How this loop's steps run tools and correct output, read once per turn."""
        return StepSettings()

    async def run_turn(self, turn: ActiveTurn) -> None:
        """Start ``turn``, run its steps and record its end before returning."""
        raise NotImplementedError
