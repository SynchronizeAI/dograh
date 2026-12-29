"""Per-agent execution state beneath one call-owned :class:`PipecatEngine`.

A call has one engine, one conversation and one persistent pipeline. What a
*visit* to an agent owns -- the pinned workflow definition and graph, the node
it is on, the model clients resolved from that definition, and (when agent
transfer is enabled) the child worker running its generation stage -- lives
here, so replacing the agent is replacing one of these rather than rebuilding
the call.

Two shapes use the same object:

* **Child.** ``worker`` is a worker of its own, bridged onto the call's bus.
  Every cascade call runs this shape, whether or not it ever transfers.
  Retiring it tears down that worker without touching the call.
* **Call-owned.** ``worker`` is the call's own :class:`PipelineWorker` and
  ``is_child`` is False. This is the realtime shape: one speech-to-speech
  service consumes the caller's audio directly, so there is no generation
  stage to lift into a worker, and such a call cannot transfer.

Every asynchronous operation started on behalf of a visit carries its
``visit_id``, so a result arriving after the agent has changed can be
attributed to the visit that asked for it rather than to whichever agent
happens to be active when it lands.
"""

from __future__ import annotations

import asyncio
import copy
import os
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from loguru import logger
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    Frame,
    FunctionCallResultProperties as CallProps,
    LLMContextFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.worker import PipelineWorker
from pipecat.services.llm_service import (
    FunctionCallHandler,
    FunctionCallParams,
    FunctionCallRunnerItem,
    LLMService,
)

from api.schemas.tool import ToolMessages
from api.services.workflow.tool_execution import ToolExecutionOwner

if TYPE_CHECKING:
    from pipecat.processors.aggregators.llm_context import LLMContext

    from api.services.workflow.pipecat_engine import PipecatEngine
    from api.services.workflow.workflow_graph import Node, WorkflowGraph


# How long a retiring agent gets to drain and shut its worker down. Past this
# the call carries on without it: a stuck provider connection must not hold a
# live caller.
AGENT_RETIRE_TIMEOUT_SECONDS = 10.0


def _validation_rules(schema: dict[str, Any]) -> dict[str, Any]:
    rules = {key: schema[key] for key in ("type", "enum", "required") if key in schema}
    if "properties" in schema:
        rules["properties"] = {key: _validation_rules(value) for key, value in schema["properties"].items()}
    if "items" in schema:
        rules["items"] = _validation_rules(schema["items"])
    return rules


def _invalid_arguments(context: Any, name: str, arguments: Any) -> str | None:
    tools = context.tools
    if not isinstance(tools, ToolsSchema):
        return None
    advertised = next(
        (
            tool.to_default_dict()["parameters"]
            for tool in tools.standard_tools
            if tool.name == name
        ),
        None,
    )
    if advertised is None:
        return None
    schema = _validation_rules(advertised)
    if not isinstance(arguments, Mapping):
        return "Arguments must be an object"
    values = dict(arguments)
    for key, spec in schema["properties"].items():
        value, kind = values.get(key), spec.get("type")
        if kind not in ("integer", "number") or not isinstance(value, str):
            continue
        try:
            number = float(value)
            if kind == "number" or number.is_integer():
                values[key] = number if kind == "number" else int(number)
        except ValueError:
            pass
    errors = list(Draft202012Validator(schema).iter_errors(values))
    return "; ".join(e.message for e in errors[:2])[:200] or None


def new_visit_id() -> str:
    """Mint an identifier for one visit to one agent.

    A → B → A is three visits even though the first and third run the same
    definition, so this is per activation and never derived from the workflow.
    """
    return f"visit-{uuid.uuid4().hex[:12]}"


@dataclass
class AgentRuntime:
    """One agent's execution state and resources for one visit."""

    visit_id: str
    workflow_id: int
    definition_id: int | None
    workflow_name: str
    workflow: "WorkflowGraph"
    llm: Any
    inference_llm: Any
    variable_extraction_llm: Any
    # None only while the call worker is still being built; run setup binds it
    # through `PipecatEngine.call_worker`.
    worker: PipelineWorker | None = None
    tts: Any = None
    stt: Any = None
    recording_router: Any = None
    user_config: Any = None
    runtime_configuration: dict[str, Any] = field(default_factory=dict)
    model_configuration_snapshot: dict[str, Any] = field(default_factory=dict)
    is_realtime: bool = False
    # False for the call-owned runtime, whose worker is the call itself and
    # must never be shut down by a retirement.
    is_child: bool = False
    current_node: "Node | None" = None
    entered_at: float | None = None
    exited_at: float | None = None
    # Why this visit ended: "transferred", "call_ended", "rolled_back", or
    # None while it is still running.
    exit_reason: str | None = None
    # Set when this visit's pipeline reported a failure it cannot work
    # through. A destination that fails before commit fails the transfer; the
    # running agent failing ends the call.
    error: str | None = None
    retired: bool = False
    greeting_override: dict | None = None
    tools: Any = None
    system_prompt: str = ""
    mcp_sessions: dict[str, Any] = field(default_factory=dict)
    tool_tasks: set[asyncio.Task] = field(default_factory=set, repr=False)
    _tool_execution_owner: ToolExecutionOwner | None = field(
        default=None, init=False, repr=False
    )
    _transition_siblings: dict[str, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    # Batches held quiet for an end transition, with what each item asked for.
    _ending_batches: dict[str, list[tuple[FunctionCallRunnerItem, bool | None]]] = (
        field(default_factory=dict, init=False, repr=False)
    )
    _tool_handlers: dict[
        FunctionCallHandler,
        tuple[
            FunctionCallHandler,
            float | None,
            Callable[[], bool],
            ToolMessages | None,
            bool,
            bool,
        ],
    ] = field(default_factory=dict, init=False, repr=False)

    def bind_tool(
        self,
        engine: PipecatEngine,
        handler: FunctionCallHandler,
        *,
        is_node_transition: bool = False,
        timeout_secs: float | None = None,
        messages: ToolMessages | None = None,
        cancel_on_finish: bool = False,
    ) -> FunctionCallHandler:
        """Keep accepted ordinary tools alive when this visit is cancelled."""
        if self._tool_execution_owner is None:
            self._tool_execution_owner = ToolExecutionOwner(engine, self)
            if isinstance(self.llm, LLMService):
                self.llm.add_event_handler(
                    "on_function_calls_prepared", self._prepare_tool_calls
                )

        def can_accept() -> bool:
            return engine.agent_can_act(self)

        async def run(params: FunctionCallParams) -> None:
            tool_call_id = params.tool_call_id
            if is_node_transition and (detail := _invalid_arguments(
                params.context,
                params.function_name,
                params.arguments,
            )):
                await params.result_callback(
                    {"status": "invalid", "retryable": False,
                     "error": "invalid_arguments", "detail": detail},
                    properties=CallProps(is_error=True),
                )
                return
            siblings = self._transition_siblings.pop(tool_call_id, None)
            if is_node_transition and siblings:
                tasks = [
                    execution.task
                    for tool_call_id in siblings
                    if (execution := self._tool_execution_owner.get(tool_call_id))
                    is not None
                    and execution.task is not None
                    and not execution.cancel_on_finish
                ]
                if tasks:
                    await asyncio.shield(
                        asyncio.gather(*tasks, return_exceptions=True)
                    )
                failed = any(
                    (execution := self._tool_execution_owner.get(s)) is not None
                    and not execution.cancel_on_finish
                    and execution.task is not None
                    and execution.task.done()
                    and (
                        bool(
                            execution.properties
                            and execution.properties.is_error
                        )
                        or (
                            isinstance(execution.result, dict)
                            and execution.result.get("status") in {"error", "unknown"}
                        )
                    )
                    for s in siblings
                )
                if failed:
                    await params.result_callback(
                        {"status": "not_run", "retryable": True, "error": "same_response_tool_failed",
                         "detail": "A tool in this response failed; the call was not ended"},
                        properties=CallProps(is_error=True, run_llm=True),
                    )
                    return
            if not is_node_transition:
                execution = self._tool_execution_owner.get(tool_call_id)
                if execution is None and can_accept():
                    execution = self._tool_execution_owner.start(
                        handler, params, timeout_secs, messages
                    )
                    execution.cancel_on_finish = cancel_on_finish
                if execution is not None:
                    await self._tool_execution_owner.set_result_callback(
                        execution, params.result_callback
                    )
                    await asyncio.shield(execution.task)
                    await self._tool_execution_owner.deliver(execution)
                    return
            if not engine.agent_can_act(self):
                logger.info(
                    "Skipping inactive tool {} [{}] (visit={})",
                    params.function_name,
                    params.tool_call_id,
                    self.visit_id,
                )
                await params.result_callback(
                    {"status": "skipped", "reason": "agent_inactive"},
                    properties=CallProps(run_llm=False),
                )
                return
            task = asyncio.current_task()
            self.tool_tasks.add(task)
            try:
                await handler(params)
            finally:
                self.tool_tasks.discard(task)

        @wraps(handler)
        async def bound(params: FunctionCallParams) -> None:
            if params.tool_call_id not in self._ending_batches:
                return await run(params)
            forward = params.result_callback

            async def report(result, *, properties=None):
                self._reopen_if_not_ending(engine, params.tool_call_id)
                await forward(result, properties=properties)

            reporting = copy.copy(params)
            reporting.result_callback = report
            try:
                await run(reporting)
            finally:
                self._reopen_if_not_ending(engine, params.tool_call_id)

        self._tool_handlers[bound] = (
            handler,
            timeout_secs,
            can_accept,
            messages,
            is_node_transition,
            cancel_on_finish,
        )
        return bound

    def _reopen_if_not_ending(self, engine: PipecatEngine, tool_call_id: str) -> None:
        """A refused end leaves the call going: its batch may make the model speak.

        An open request of that batch would otherwise answer into silence.
        """
        if not engine._closing_pending:
            for item, run_llm in self._ending_batches.pop(tool_call_id, ()):
                item.run_llm = run_llm

    async def _prepare_tool_calls(
        self, llm: LLMService, runner_items: Sequence[FunctionCallRunnerItem]
    ) -> None:
        """Accept the whole batch before a transition can tear down its worker."""
        nodes = getattr(self.workflow, "nodes", None) or {}
        ends = {
            edge.get_function_name()
            for edge in (self.current_node.out_edges if self.current_node and nodes else ())
            if nodes[edge.target].is_end
        }
        if ending := next(
            (i for i in runner_items if i.function_name in ends and not i.error), None
        ):
            self._ending_batches[ending.tool_call_id] = [
                (item, item.run_llm) for item in runner_items
            ]
            for item in runner_items:
                item.run_llm = False
        round_allowed: bool | None = None
        accepted: set[str] = {item.tool_call_id for item in runner_items if item.error}
        transitions: list[str] = []
        for item in runner_items:
            if item.error:
                continue
            binding = self._tool_handlers.get(item.registry_item.handler)
            if binding is None:
                continue
            handler, timeout_secs, can_accept, messages, transition, cancel = binding
            if not can_accept():
                continue
            if transition:
                transitions.append(item.tool_call_id)
                continue
            if round_allowed is None:
                round_allowed = self._tool_execution_owner.start_round(item.context)
            params = FunctionCallParams(
                function_name=item.function_name,
                tool_call_id=item.tool_call_id,
                arguments=item.arguments,
                context=item.context,
                llm=llm,
                pipeline_worker=llm.pipeline_worker,
                result_callback=None,  # type: ignore[arg-type]
                app_resources=llm.pipeline_worker.app_resources,
                worker_runner=llm.pipeline_worker.worker_runner,
            )
            validation_error = _invalid_arguments(item.context, item.function_name, item.arguments)
            rejection = ({"status": "invalid", "retryable": False, "error": "invalid_arguments",
                          "detail": validation_error} if validation_error else
                         {"status": "error", "retryable": False, "error": "tool_step_limit",
                          "detail": "No more tool calls this turn; tell the caller what is known and offer a next step"}
                         if not round_allowed else None)
            effective_timeout = item.registry_item.timeout_secs or timeout_secs or llm._function_call_timeout_secs
            execution = self._tool_execution_owner.start(
                handler,
                params,
                effective_timeout,
                messages,
                rejection=rejection,
            )
            execution.cancel_on_finish = cancel
            accepted.add(item.tool_call_id)
        if self._tool_execution_owner is not None:
            self._tool_execution_owner.release_background()

        if accepted:
            for tool_call_id in transitions:
                self._transition_siblings[tool_call_id] = accepted.copy()

    async def finish_tool_calls(self) -> None:
        if self._tool_execution_owner is not None:
            await self._tool_execution_owner.finish()

    async def cancel_tools(self):
        """Cancel workflow control and pending requests; other tools keep running."""
        self.stop_tool_messages()
        tasks = [t for t in self.tool_tasks if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        if self._tool_execution_owner is not None:
            tasks += self._tool_execution_owner.close_pending()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def unanswered_requests(self) -> list[str]:
        owner = self._tool_execution_owner
        return owner.unanswered() if owner else []

    def stop_tool_messages(self) -> None:
        if self._tool_execution_owner is not None:
            self._tool_execution_owner.stop_messages()

    async def close_mcp_sessions(self):
        await self.finish_tool_calls()
        for session in reversed(list(self.mcp_sessions.values())):
            await session.close_managed()
        self.mcp_sessions.clear()

    _close_task: asyncio.Task | None = field(default=None, init=False, repr=False)

    # -- execution -------------------------------------------------------

    def fixed_line_tools(self) -> set[str]:
        """Tools of the current node whose edge plays transition speech.

        Empty while the recording router is routing: it parses the model's own
        text frames, which holding the response would replace.
        """
        if self.recording_router is not None and self.recording_router.enabled:
            return set()
        edges = self.current_node.out_edges if self.current_node else ()
        return {
            e.get_function_name()
            for e in edges
            if e.transition_speech
            or (
                e.data.transition_speech_type == "audio"
                and e.data.transition_speech_recording_id
            )
        }

    async def queue_frame(self, frame: Frame) -> None:
        """Queue a frame at the head of this agent's own pipeline."""
        if self.worker is None:
            logger.warning(
                f"Agent visit {self.visit_id} has no worker yet; dropping {frame}"
            )
            return
        await self.worker.queue_frame(frame)

    async def speak(
        self,
        text: str,
        *,
        append_to_context: bool = False,
        persist_to_logs: bool = True,
    ) -> None:
        """Speak configured text through this agent's TTS voice."""
        await self.queue_frame(
            TTSSpeakFrame(
                text,
                append_to_context=append_to_context,
                persist_to_logs=persist_to_logs,
            )
        )

    async def run_llm(self, context: "LLMContext") -> None:
        """Ask this agent's LLM for a generation against the shared context.

        A child agent's LLM heads its own pipeline, so the request is queued
        at the worker like any speech queued for that agent, and generation
        follows that speech in order. The call-owned agent queues on the LLM
        service itself so the request lands after whatever gate sits in front
        of the generation stage, matching how the single-worker pipeline has
        always started a node's opening turn.
        """
        if self.is_child and self.worker is not None:
            await self.queue_frame(LLMContextFrame(context))
        else:
            await self.llm.queue_frame(LLMContextFrame(context))

    # -- lifecycle -------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether this visit's worker is still able to do work."""
        if self.retired or self.worker is None:
            return False
        return not self.worker.has_finished()

    async def wait_until_started(self, timeout: float = 10.0) -> bool:
        """Wait for this agent's worker to reach a usable, started state.

        Registration, ``add_workers()`` returning, and an activation message
        being sent are all short of this: activation only takes effect once
        the worker has started (``BaseWorker._maybe_activate``), so a
        destination that is merely registered would swallow its activation.
        """
        if not self.is_child or self.worker is None:
            return True

        async def _wait() -> None:
            while self.worker.started_at is None:
                if self.worker.has_finished():
                    raise RuntimeError(
                        f"Agent worker '{self.worker.name}' finished before starting"
                    )
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(_wait(), timeout=timeout)
            return True
        except (asyncio.TimeoutError, RuntimeError) as e:
            logger.warning(f"Agent visit {self.visit_id} never became ready: {e}")
            return False

    async def retire(self, reason: str | None = None) -> None:
        """Drain and release this visit without ending the call."""
        await self._close(reason, drain=True)

    async def abort(self, reason: str | None = None) -> None:
        """Cancel this visit locally; finish cleanup even if its caller exits."""
        await self._close(reason, drain=False)

    async def _close(self, reason: str | None, *, drain: bool) -> None:
        if self._close_task is None:
            self.retired = True
            self.exit_reason = self.exit_reason or reason
            self._close_task = asyncio.create_task(
                self._release(reason, drain=drain), name=f"retire:{self.visit_id}"
            )
        elif not drain and self.is_child and self.worker is not None:
            # A hangup can interrupt an earlier graceful retirement.
            await self.worker.cancel(reason=reason)
        await asyncio.shield(self._close_task)

    async def _release(self, reason: str | None, *, drain: bool) -> None:
        try:
            if (
                self.is_child
                and self.worker is not None
                and not self.worker.has_finished()
            ):
                if drain:
                    await self.worker.stop_when_done()
                else:
                    await self.worker.cancel(reason=reason)
                try:
                    await asyncio.wait_for(
                        self.worker.wait(), AGENT_RETIRE_TIMEOUT_SECONDS
                    )
                except TimeoutError:
                    logger.warning(f"Agent {self.visit_id} did not finish; cancelling")
                    await self.worker.cancel(reason=reason)
        finally:
            await self.close_mcp_sessions()

    def describe(self) -> dict[str, Any]:
        """Summarize this visit for the call's visit history."""
        description = {
            "visit_id": self.visit_id,
            "workflow_id": self.workflow_id,
            "workflow_name": self.workflow_name,
            "definition_id": self.definition_id,
            "runtime_configuration": dict(self.runtime_configuration),
            "entered_at": self.entered_at,
            "exited_at": self.exited_at,
            "exit_reason": self.exit_reason,
            "error": self.error,
            "node": self.current_node.name if self.current_node else None,
        }
        fallback_metrics = getattr(self.llm, "fallback_metrics", None)
        if isinstance(fallback_metrics, dict):
            description["llm_fallback_metrics"] = fallback_metrics
        tts_fallback_metrics = getattr(self.tts, "fallback_metrics", None)
        if isinstance(tts_fallback_metrics, dict):
            description["tts_fallback_metrics"] = tts_fallback_metrics
        stt_metrics = getattr(self.stt, "fallback_metrics", None)
        if isinstance(stt_metrics, dict):
            description["stt_fallback_metrics"] = stt_metrics
        if engine_build := os.getenv("ENGINE_BUILD"):
            description["engine_build"] = engine_build
        return description
