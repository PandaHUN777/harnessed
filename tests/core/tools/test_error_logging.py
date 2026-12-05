import logging

import pytest

from harnessed.kernel import Scope
from harnessed.models import ToolCall
from harnessed.tools import ToolError, ToolRegistry
from harnessed.tools.parameters import DisabledToolParameterError

_LOGGER = "harnessed.tools.registry"


@pytest.mark.parametrize(
    ("error", "level", "message", "result_text"),
    [
        (
            ToolError("Choose an existing project."),
            logging.INFO,
            "Tool lookup rejected the call",
            "Choose an existing project.",
        ),
        (
            DisabledToolParameterError("Disabled tool parameter: archived"),
            logging.INFO,
            "Tool lookup rejected the call",
            "Disabled tool parameter: archived",
        ),
        (TimeoutError(), logging.WARNING, "Tool lookup timed out", "lookup failed: TimeoutError"),
        (RuntimeError("boom"), logging.ERROR, "Tool lookup failed", "lookup failed: RuntimeError"),
    ],
)
async def test_tool_error_logging_preserves_the_result(error, level, message, result_text, caplog):
    async with Scope() as scope:
        registry = ToolRegistry(scope)

        @registry.tool
        def lookup() -> str:
            raise error

        with caplog.at_level(logging.INFO, logger=_LOGGER):
            result = await registry.execute(ToolCall("lookup"))

    assert result.is_error and result.content == result_text
    (record,) = [record for record in caplog.records if record.name == _LOGGER]
    assert (record.levelno, record.getMessage()) == (level, message)
    if level == logging.ERROR:
        assert record.exc_info is not None and record.exc_info[1] is error
    else:
        assert record.exc_info is None


async def test_custom_formatter_preserves_expected_rejection_logging(caplog):
    async with Scope() as scope:
        registry = ToolRegistry(scope)

        @registry.tool
        def lookup() -> str:
            raise ToolError("Choose an existing project.")

        def custom(call: ToolCall, error: Exception) -> str:
            return f"{call.name}: {error}"

        with caplog.at_level(logging.INFO, logger=_LOGGER):
            result = await registry.execute(ToolCall("lookup"), error_formatter=custom)

    assert result.is_error and result.content == "lookup: Choose an existing project."
    (record,) = [record for record in caplog.records if record.name == _LOGGER]
    assert (record.levelno, record.getMessage(), record.exc_info) == (
        logging.INFO,
        "Tool lookup rejected the call",
        None,
    )
