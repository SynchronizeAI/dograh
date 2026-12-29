"""Execute accepted tools independently of an agent's pipeline tasks."""

import asyncio
import copy
import json
import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger
from pipecat.frames.frames import FunctionCallResultProperties, LLMContextFrame
from pipecat.processors.aggregators import async_tool_messages
from pipecat.processors.aggregators.llm_context import LLMSpecificMessage
from pipecat.services.llm_service import FunctionCallHandler, FunctionCallParams

from api.schemas.tool import ToolMessages
from api.services.workflow.tool_messages import ToolMessageSession

if TYPE_CHECKING:
    from api.services.workflow.agent_runtime import AgentRuntime
    from api.services.workflow.pipecat_engine import PipecatEngine

DEFAULT_TOOL_TIMEOUT_SECONDS = 10.0
MAX_TOOL_ROUNDS_PER_TURN = 4


@dataclass
class ToolExecution:
    task: asyncio.Task[None] | None = None
    cancel_on_finish: bool = False
    pending: bool = False  # Only waiting for an answer: safe to close.
    unanswered: str | None = None  # What was asked, if closed while waiting.
    result: Any = None
    properties: FunctionCallResultProperties | None = None
    received_result: bool = False
    delivered: bool = False
    messages: ToolMessageSession | None = None
    result_callback: Any = None
    # What a background call says ahead of its answer, not yet given to the model.
    waiting: list[Any] = field(default_factory=list)


class HeardReplies:
    """Mark the tool results the caller has heard a reply to.

    A speech playback observer: a generation replies to the results it could
    read when it was asked for, and is heard when its own words start playing.
    """

    def __init__(self, engine: "PipecatEngine"):
        self._engine = engine
        self._asked: dict[Any, list[dict]] = {}  # by LLM, until its response starts
        self._replies: dict[str, list[dict]] = {}  # by speech id

    def before_process(self, llm: Any, frame: Any) -> None:
        if not isinstance(frame, LLMContextFrame):
            return
        records = {
            r["tool_call_id"]: r
            for r in self._engine._gathered_context.get("tool_results", [])
        }
        read = self._asked[llm] = []
        # What is said once the call is closing is a goodbye, not a reply.
        if not records or self._engine._closing_pending:
            return
        for message in frame.context.get_messages():
            if isinstance(message, LLMSpecificMessage) or message.get("content") == "IN_PROGRESS":
                continue
            payload = async_tool_messages.parse_message(message)
            if payload and payload.status != "finished":
                continue
            call_id = payload.tool_call_id if payload else message.get("tool_call_id")
            if call_id in records:
                read.append(records[call_id])

    def on_response_started(self, source: Any, speech_id: str) -> None:
        self._replies[speech_id] = self._asked.pop(source, [])

    def on_output(self, speech_id: str) -> None:
        # Only a response that had words of its own is pending, and only its
        # synthesized audio counts as played seconds.
        speech = self._engine.speech_playback.pending.get(speech_id)
        if speech and speech.played_seconds:
            for record in self._replies.pop(speech_id, ()):
                record["caller_heard_reply"] = True

    def on_playback_expected(self, speech_id: str) -> None: ...
    def on_speech_finished(self, speech_id: str, outcome: Any) -> None: ...
    def on_response_expected(self, source: Any) -> None: ...
    def on_playback_finished(self, speech_id: str) -> None: ...
    def on_playback_cancelled(self, outcome: Any) -> None: ...


class ToolExecutionOwner:
    """Keep invocation tasks and results alive until run finalization.

    The pipeline may cancel its waiter, but only the tool's own deadline
    cancels the execution. Completed entries prevent duplicate invocations.
    """

    def __init__(self, engine: "PipecatEngine", agent: "AgentRuntime"):
        self._engine = engine
        self._agent = agent
        self._executions: dict[str, ToolExecution] = {}
        self._pending: set[str] = set()
        self._message_owner: str | None = None
        self._finishing = False
        self._tool_rounds, self._tools_before_limit = 0, None

    def start_round(self, context: Any) -> bool:
        self._tool_rounds += 1
        if self._tool_rounds == MAX_TOOL_ROUNDS_PER_TURN + 1:
            self._tools_before_limit = context.tools
            context.set_tools([])
        return self._tool_rounds <= MAX_TOOL_ROUNDS_PER_TURN

    def reset_rounds(self, context: Any) -> None:
        if self._tools_before_limit is not None:
            context.set_tools(self._tools_before_limit)
        self._tool_rounds, self._tools_before_limit = 0, None

    def get(self, tool_call_id: str) -> ToolExecution | None:
        return self._executions.get(tool_call_id)

    async def set_result_callback(self, execution: ToolExecution, callback: Any) -> None:
        execution.result_callback = callback
        await self._tell_waiting(execution)

    async def _tell_waiting(self, execution: ToolExecution) -> None:
        while (
            execution.waiting
            and execution.result_callback is not None
            and self._engine.agent_can_act(self._agent)
        ):
            closing = getattr(self._engine, "_closing_pending", False)
            await execution.result_callback(
                execution.waiting.pop(0),
                # Unless the call is closing, the batch decides whether to speak.
                properties=FunctionCallResultProperties(
                    is_final=False, run_llm=False if closing else None
                ),
            )

    async def deliver(self, execution: ToolExecution) -> None:
        if (
            execution.delivered
            or execution.result_callback is None
            or not self._engine.agent_can_act(self._agent)
        ):
            return
        execution.delivered = True
        if getattr(self._engine, "_closing_pending", False):
            execution.properties = execution.properties or FunctionCallResultProperties()
            execution.properties.run_llm = False
        if execution.properties is None:
            await execution.result_callback(execution.result)
        else:
            await execution.result_callback(
                execution.result, properties=execution.properties
            )

    def start(
        self,
        handler: FunctionCallHandler,
        params: FunctionCallParams,
        timeout_secs: float | None,
        messages: ToolMessages | None = None,
        rejection: dict[str, Any] | None = None,
    ) -> ToolExecution:
        existing = self.get(params.tool_call_id)
        if existing is not None:
            return existing
        execution = ToolExecution()
        self._executions[params.tool_call_id] = execution
        # Acceptance is synchronous and follows provider call order, before any
        # handler starts. Streamed additions join the same pending group.
        if not self._pending:
            self._message_owner = None
        self._pending.add(params.tool_call_id)
        if self._message_owner is None and messages:
            self._message_owner = params.tool_call_id
            execution.messages = ToolMessageSession(
                self._engine, self._agent, params.tool_call_id, messages
            )
            execution.messages.start()
        execution.task = asyncio.create_task(
            self._execute(
                execution, handler, params, timeout_secs or DEFAULT_TOOL_TIMEOUT_SECONDS,
                rejection,
            ),
            name=f"tool:{self._agent.visit_id}:{params.tool_call_id}",
        )
        return execution

    async def _execute(
        self,
        execution: ToolExecution,
        handler: FunctionCallHandler,
        params: FunctionCallParams,
        timeout_secs: float,
        rejection: dict[str, Any] | None,
    ) -> None:
        async def capture(
            result: Any, *, properties: FunctionCallResultProperties | None = None
        ) -> None:
            if execution.received_result:
                return
            execution.result = result
            execution.properties = properties
            execution.received_result = properties is None or properties.is_final

        owned_params = copy.copy(params)
        owned_params.result_callback = capture
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_secs
        owned_params._tool_deadline_at = deadline
        owned_params._tool_idempotency_key = (
            f"{self._engine._workflow_run_id}:{params.tool_call_id}"
        )

        async def pending(data: Any) -> None:
            execution.pending = True
            if self._finishing or not self._engine.agent_can_act(self._agent):
                raise asyncio.CancelledError  # before another request is sent
            # What a background call says while it waits reaches the model ahead
            # of its answer. The server leaves the body empty when it has no news.
            if execution.cancel_on_finish and data:
                execution.waiting.append(data)
                await self._tell_waiting(execution)

        owned_params._tool_pending = pending

        def fail(status: str, error: str) -> None:
            execution.result = {"status": status, "retryable": False, "error": error}
            execution.properties = FunctionCallResultProperties(is_error=True)
            execution.received_result = True

        try:
            if rejection:
                execution.result, execution.properties = rejection, FunctionCallResultProperties(is_error=True)
            for attempt in (range(2) if not rejection else ()):
                execution.received_result = False
                remaining = deadline - loop.time()
                if remaining <= 0:
                    fail("unknown", "tool_timeout")
                    break
                try:
                    async with asyncio.timeout(remaining):
                        await handler(owned_params)
                except TimeoutError:
                    fail("unknown", "tool_timeout")
                    break
                if not execution.received_result:
                    fail("error", "missing_tool_result")
                if not (attempt == 0 and execution.properties and execution.properties.is_error and
                        isinstance(execution.result, dict) and execution.result.get("retryable") is True):
                    break
                delay = random.uniform(0.05, 0.15)
                if deadline - loop.time() <= delay + 0.05:
                    break
                await asyncio.sleep(delay)
        except asyncio.CancelledError:
            fail("unknown", "tool_cancelled")
            if execution.pending:
                execution.properties.run_llm = False
                asked = json.dumps(dict(params.arguments), ensure_ascii=False, default=str)
                execution.unanswered = f"{params.function_name} {asked}"
            raise
        except Exception as exc:  # noqa: BLE001 - isolate failures of arbitrary tool handlers
            fail("error", "tool_internal_error")
            logger.exception(
                "Tool {} [{}] failed", params.function_name, params.tool_call_id
            )
        finally:
            if execution.messages:
                execution.messages.stop()
            self._pending.discard(params.tool_call_id)
            status = "failed" if execution.properties and execution.properties.is_error else "completed"
            record = {
                "visit_id": self._agent.visit_id,
                "tool_call_id": params.tool_call_id,
                "function_name": params.function_name,
                "arguments": dict(params.arguments),
                "status": status,
                "result": execution.result,
                "caller_heard_reply": False,
            }
            self._engine.record_tool_result(record)
            logger.info(
                "Tool {} [{}] finished: {} (run={}, visit={})",
                params.function_name,
                params.tool_call_id,
                status,
                self._engine._workflow_run_id,
                self._agent.visit_id,
            )
            await self.deliver(execution)

    def stop_messages(self) -> None:
        """Retire speech without cancelling accepted tool side effects."""
        for execution in self._executions.values():
            if execution.messages:
                execution.messages.stop()

    def unanswered(self) -> list[str]:
        return [e.unanswered for e in self._executions.values() if e.unanswered]

    def release_background(self) -> None:
        """Background tools do not keep later tools from their waiting lines."""
        self._pending -= {
            tool_call_id
            for tool_call_id, e in self._executions.items()
            if e.cancel_on_finish
        }

    def close_pending(self) -> list[asyncio.Task]:
        """Cancel the executions that are only waiting for an answer."""
        tasks = [
            e.task
            for e in self._executions.values()
            if e.pending and e.task and not e.task.done()
        ]
        for task in tasks:
            task.cancel()
        return tasks

    async def finish(self) -> None:
        """Cancel marked and pending executions and wait for the rest."""
        self._finishing = True
        self.close_pending()
        for e in self._executions.values():
            if e.cancel_on_finish and not e.pending and e.task and not e.task.done():
                e.task.cancel()
        while pending := [
            e.task
            for e in self._executions.values()
            if e.task is not None and not e.task.done()
        ]:
            await asyncio.shield(asyncio.gather(*pending, return_exceptions=True))
        await asyncio.gather(
            *(
                e.messages.task
                for e in self._executions.values()
                if e.messages and e.messages.task
            ),
            return_exceptions=True,
        )
