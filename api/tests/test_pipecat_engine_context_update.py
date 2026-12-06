"""Tests for verifying context is updated before next LLM completion during node transitions.

This module tests that when the LLM calls a node transition function, the context is
properly updated with the function call result BEFORE the next LLM completion is triggered.

The key behavior being tested:
1. LLM calls a transition function (e.g., "collect_info")
2. The function result is added to the context
3. The new node's system prompt is set
4. Only THEN is the next LLM completion triggered

This ensures proper conversation flow where the LLM sees its previous tool call
result in the context when generating the next response.
"""

import asyncio
from types import SimpleNamespace
from typing import List
from unittest.mock import AsyncMock, patch

import pytest
from pipecat.frames.frames import LLMContextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMAssistantAggregatorParams,
    LLMContextAggregatorPair,
)
from pipecat.tests.mock_transport import MockTransport
from pipecat.transports.base_transport import TransportParams

from api.services.workflow.pipecat_engine import PipecatEngine
from api.services.workflow.workflow_graph import WorkflowGraph
from api.tests.conftest import (
    AGENT_SYSTEM_PROMPT,
    END_CALL_SYSTEM_PROMPT,
    START_CALL_SYSTEM_PROMPT,
)
from api.tests.pipecat_test_utils import run_engine_test_pipeline
from pipecat.tests import (
    ContextCapturingMockLLM,
    MockLLMService,
    MockTTSService,
)


async def run_pipeline_and_capture_context(
    workflow: WorkflowGraph,
    mock_steps: List[List],
    set_node_delay: float = 0.0,
    on_ready=None,
) -> tuple[ContextCapturingMockLLM, LLMContext]:
    """Run a pipeline with context-capturing mock LLM.

    Args:
        workflow: The workflow graph to use.
        mock_steps: List of chunk lists for each LLM generation step.
        set_node_delay: Optional delay (in seconds) to introduce in set_node
            to simulate the race condition where on_context_updated runs slowly.

    Returns:
        Tuple of (ContextCapturingMockLLM, LLMContext) for assertions.
    """
    # Create our context-capturing LLM
    llm = ContextCapturingMockLLM(mock_steps=mock_steps, chunk_delay=0.001)

    # Create MockTTSService
    tts = MockTTSService(mock_audio_duration_ms=40, frame_delay=0)

    # Create MockTransport for simulating transport behavior
    mock_transport = MockTransport(
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=16000,
            audio_out_end_silence_secs=0,
        ),
    )

    # Create LLM context
    context = LLMContext()

    # Add assistant context aggregator
    assistant_params = LLMAssistantAggregatorParams()
    context_aggregator = LLMContextAggregatorPair(
        context, assistant_params=assistant_params
    )
    assistant_context_aggregator = context_aggregator.assistant()

    # Create PipecatEngine with the workflow
    engine = PipecatEngine(
        llm=llm,
        context=context,
        workflow=workflow,
        call_context_vars={"customer_name": "Test User"},
        workflow_run_id=1,
    )

    # Wrap set_node with a delay to simulate slow on_context_updated
    if set_node_delay > 0:
        original_set_node = engine.set_node

        async def delayed_set_node(node_id: str, **kwargs):
            await asyncio.sleep(set_node_delay)
            await original_set_node(node_id, **kwargs)

        engine.set_node = delayed_set_node

    # Create the pipeline
    pipeline = Pipeline(
        [
            mock_transport.input(),
            llm,
            tts,
            mock_transport.output(),
            assistant_context_aggregator,
        ]
    )

    # Create pipeline task
    task = PipelineWorker(pipeline, params=PipelineParams(), enable_rtvi=False)

    engine.call_worker = task

    # Patch DB calls
    with patch(
        "api.db:db_client.get_organization_id_by_workflow_run_id",
        new_callable=AsyncMock,
        return_value=1,
    ):
        await run_engine_test_pipeline(
            task,
            engine,
            mock_transport,
            on_ready=(lambda: on_ready(engine)) if on_ready else None,
        )

    return llm, context


class TestContextUpdateBeforeNextCompletion:
    """Test that context is properly updated before the next LLM completion."""

    @pytest.mark.asyncio
    async def test_node_prompt_transition_description_and_speech_render_fallbacks(
        self, three_node_workflow_no_variable_extraction: WorkflowGraph
    ):
        workflow = three_node_workflow_no_variable_extraction
        node = workflow.nodes["start"]
        node.prompt = "Prompt {{x | fallback:y}}"
        edge = node.out_edges[0]
        edge.condition = "Condition {{x | fallback:y}}"
        edge.transition_speech = "Speech {{x | fallback:y}}"
        engine = PipecatEngine(
            llm=MockLLMService(mock_steps=[], chunk_delay=0),
            context=LLMContext(),
            workflow=workflow,
            call_context_vars={},
        )
        engine._register_transition_function_with_llm = AsyncMock()

        await engine._prepare_node(engine.active_agent, node, apply_settings=False)

        assert engine.active_agent.system_prompt == "Prompt y"
        assert engine.active_agent.tools.standard_tools[0].description == "Condition y"
        assert engine._register_transition_function_with_llm.await_args.args[2] == "Speech y"

    @pytest.mark.asyncio
    async def test_retired_visit_does_not_queue_transition_speech_after_extraction(
        self, three_node_workflow_no_variable_extraction: WorkflowGraph
    ):
        from dataclasses import replace

        llm = MockLLMService(mock_steps=[], chunk_delay=0)
        engine = PipecatEngine(
            llm=llm,
            context=LLMContext(),
            workflow=three_node_workflow_no_variable_extraction,
            call_context_vars={"customer_name": "Test User"},
            workflow_run_id=1,
        )
        await engine.set_node("start")
        source_agent = engine.active_agent
        source_node = source_agent.current_node
        transition = await engine._create_transition_func(
            "transition",
            "agent",
            transition_speech="Let me move you along.",
            agent=source_agent,
            source_node=source_node,
        )

        extraction_started = asyncio.Event()
        continue_extraction = asyncio.Event()

        async def wait_for_extraction(*_args, **_kwargs):
            extraction_started.set()
            await continue_extraction.wait()

        engine._perform_variable_extraction_if_needed = wait_for_extraction
        engine.queue_text_message = AsyncMock(return_value=True)
        callback = AsyncMock()
        task = asyncio.create_task(
            transition(SimpleNamespace(
                function_name="transition",
                tool_call_id="transition-call",
                arguments={},
                context=engine.context,
                result_callback=callback,
            ))
        )
        try:
            await asyncio.wait_for(extraction_started.wait(), 1)
            destination = replace(source_agent, visit_id="visit-destination")
            engine.install_agent(destination, previous=source_agent)
        finally:
            continue_extraction.set()
            await asyncio.gather(task, return_exceptions=True)

        assert callback.await_args.args[0]["status"] == "error"
        engine.queue_text_message.assert_not_awaited()
        assert engine.active_agent is destination
        assert engine.active_agent.current_node is source_node

    @pytest.mark.asyncio
    @pytest.mark.parametrize("speech_type", ["text", "audio"])
    async def test_parallel_transitions_only_queue_speech_for_the_winner(
        self,
        three_node_workflow_no_variable_extraction: WorkflowGraph,
        speech_type: str,
    ):
        from api.services.pipecat.speech_playback import PlaybackOutcome

        llm = MockLLMService(mock_steps=[], chunk_delay=0)
        engine = PipecatEngine(
            llm=llm,
            context=LLMContext(),
            workflow=three_node_workflow_no_variable_extraction,
            call_context_vars={"customer_name": "Test User"},
            workflow_run_id=1,
        )
        await engine.set_node("start")
        source_node = engine.active_agent.current_node
        if speech_type == "text":
            transition_speech = {"transition_speech": "Let me move you along."}
        else:
            engine._fetch_recording_audio = object()
            transition_speech = {
                "transition_speech_type": "audio",
                "transition_speech_recording_id": "1",
            }
        transitions = [
            await engine._create_transition_func(
                name,
                "agent",
                **transition_speech,
                agent=engine.active_agent,
                source_node=source_node,
            )
            for name in ("first_transition", "second_transition")
        ]

        extraction_count = 0
        both_extracted = asyncio.Event()
        continue_extraction = asyncio.Event()
        speech_entered = asyncio.Event()
        continue_speech = asyncio.Event()
        speech_count = 0

        async def wait_for_extraction(*_args, **_kwargs):
            nonlocal extraction_count
            extraction_count += 1
            if extraction_count == 2:
                both_extracted.set()
            await continue_extraction.wait()

        async def queue_speech(*_args, **_kwargs):
            nonlocal speech_count
            speech_count += 1
            speech_entered.set()
            await continue_speech.wait()
            if speech_type == "text":
                return True
            return SimpleNamespace(
                outcome=PlaybackOutcome.PLAYED, text="Please hold."
            )

        engine._perform_variable_extraction_if_needed = wait_for_extraction
        if speech_type == "text":
            engine.queue_text_message = AsyncMock(side_effect=queue_speech)
        else:
            engine.queue_speech = AsyncMock(side_effect=queue_speech)
        callbacks = [AsyncMock(), AsyncMock()]
        tasks = [
            asyncio.create_task(
                transition(SimpleNamespace(
                    function_name=name,
                    tool_call_id=f"{name}-call",
                    arguments={},
                    context=engine.context,
                    result_callback=callback,
                ))
            )
            for transition, callback, name in zip(
                transitions,
                callbacks,
                ("first_transition", "second_transition"),
            )
        ]
        speech_count_before_release = None
        try:
            await asyncio.wait_for(both_extracted.wait(), 1)
            continue_extraction.set()
            await asyncio.wait_for(speech_entered.wait(), 1)
            await asyncio.sleep(0)
            speech_count_before_release = speech_count
        finally:
            continue_extraction.set()
            continue_speech.set()
            await asyncio.gather(*tasks, return_exceptions=True)

        results = [callback.await_args.args[0] for callback in callbacks]
        assert speech_count_before_release == 1
        assert sum(result["status"] == "done" for result in results) == 1
        assert sum(result["status"] == "error" for result in results) == 1
        if speech_type == "text":
            engine.queue_text_message.assert_awaited_once()
        else:
            engine.queue_speech.assert_awaited_once()
        assert engine.active_agent.current_node is not source_node

    @pytest.mark.asyncio
    async def test_transition_speech_is_added_to_llm_context(
        self, three_node_workflow: WorkflowGraph
    ):
        transition_speech = "Is there anything else I can help with?"
        three_node_workflow.edges[0].transition_speech = transition_speech
        mock_steps = [
            MockLLMService.create_function_call_chunks(
                function_name="collect_info", arguments={}, tool_call_id="call_enter"
            ),
            MockLLMService.create_function_call_chunks(
                function_name="end_call", arguments={}, tool_call_id="call_end"
            ),
            MockLLMService.create_text_chunks("Goodbye!"),
        ]

        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow, mock_steps=mock_steps
        )

        end_context = llm.get_context_at_step(2)
        assert end_context is not None
        assert any(
            message.get("role") == "assistant"
            and message.get("content") == transition_speech
            for message in end_context["messages"]
        )

    @pytest.mark.asyncio
    async def test_single_transition_updates_context_before_next_completion(
        self, three_node_workflow: WorkflowGraph
    ):
        """Test that a single transition function call updates context before next LLM generation.

        Scenario:
        1. Start node generates response with "collect_info" function call
        2. Engine processes the function call and transitions to agent node
        3. VERIFY: Before agent node's LLM generation, context should have:
           - The tool call result from "collect_info"
           - The agent node's system prompt (not start node's)

        This test introduces a delay in set_node (called by on_context_updated) to simulate
        the race condition where the context frame might reach the LLM before the node
        transition completes. The test verifies the context is still correctly updated.
        """
        # Step 0 (Start node): call collect_info to transition to agent
        step_0_chunks = MockLLMService.create_function_call_chunks(
            function_name="collect_info",
            arguments={},
            tool_call_id="call_transition_1",
        )

        # Step 1 (Agent node): call end_call to transition to end
        step_1_chunks = MockLLMService.create_function_call_chunks(
            function_name="end_call",
            arguments={},
            tool_call_id="call_transition_2",
        )

        # Step 2 (End node): text response (end node has no outgoing edges)
        step_2_chunks = MockLLMService.create_text_chunks("Goodbye!")

        mock_steps = [step_0_chunks, step_1_chunks, step_2_chunks]

        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow,
            mock_steps=mock_steps,
            set_node_delay=0.05,  # Introduce 50ms delay in set_node
        )

        # Should have been called 3 times: start node, agent node, end node
        assert llm.get_current_step() == 3, (
            f"Expected 3 LLM generations (start, agent, end), got {llm.get_current_step()}"
        )

        # Verify step 0 (start node) had start node's system prompt
        step_0_prompt = llm.get_system_prompt_at_step(0)
        assert START_CALL_SYSTEM_PROMPT in step_0_prompt, (
            f"Step 0 should have start node prompt, got: {step_0_prompt[:100]}"
        )

        # Verify step 1 (agent node) had:
        # 1. The agent node's system prompt (not start node's)
        step_1_prompt = llm.get_system_prompt_at_step(1)
        assert AGENT_SYSTEM_PROMPT in step_1_prompt, (
            f"Step 1 should have agent node prompt, got: {step_1_prompt[:100]}"
        )
        assert START_CALL_SYSTEM_PROMPT not in step_1_prompt, (
            "Step 1 should NOT have start node prompt anymore"
        )

        # 2. The tool call result from collect_info
        step_1_context = llm.get_context_at_step(1)
        assert step_1_context is not None, "Should have captured context at step 1"

        # Look for the tool response message in the context
        has_tool_response = any(
            msg.get("role") == "tool" or msg.get("tool_call_id")
            for msg in step_1_context["messages"]
        )
        assert has_tool_response, (
            f"Step 1 should have tool response in context. Messages: "
            f"{[m.get('role') for m in step_1_context['messages']]}"
        )

    @pytest.mark.asyncio
    async def test_sequential_transitions_maintain_correct_context(
        self, three_node_workflow: WorkflowGraph
    ):
        """Test that sequential transitions maintain correct context at each step.

        Scenario:
        1. Start node: LLM calls "collect_info" -> transitions to agent
        2. Agent node: LLM calls "end_call" -> transitions to end
        3. Each step should have the correct system prompt and previous tool results

        This test also introduces a delay in set_node to verify the race condition
        is handled correctly.
        """
        # Step 0 (Start node): call collect_info to transition to agent
        step_0_chunks = MockLLMService.create_function_call_chunks(
            function_name="collect_info",
            arguments={},
            tool_call_id="call_transition_1",
        )

        # Step 1 (Agent node): call end_call to transition to end
        step_1_chunks = MockLLMService.create_function_call_chunks(
            function_name="end_call",
            arguments={},
            tool_call_id="call_transition_2",
        )

        # Step 2 (End node): text response
        step_2_chunks = MockLLMService.create_text_chunks("Goodbye!")

        mock_steps = [step_0_chunks, step_1_chunks, step_2_chunks]

        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow,
            mock_steps=mock_steps,
            set_node_delay=0.05,  # Introduce 50ms delay in set_node
        )

        # Verify all three nodes were executed
        assert llm.get_current_step() == 3, (
            f"Expected 3 steps, got {llm.get_current_step()}"
        )

        # Step 0: Start node - should have start prompt
        assert START_CALL_SYSTEM_PROMPT in llm.get_system_prompt_at_step(0)

        # Step 1: Agent node - should have agent prompt
        assert AGENT_SYSTEM_PROMPT in llm.get_system_prompt_at_step(1)

        # Step 2: End node - should have end prompt
        assert END_CALL_SYSTEM_PROMPT in llm.get_system_prompt_at_step(2)

        # Verify each subsequent step has the previous tool results
        step_1_ctx = llm.get_context_at_step(1)
        step_2_ctx = llm.get_context_at_step(2)

        # Step 1 should have tool result from collect_info
        step_1_has_tool = any(
            msg.get("role") == "tool" or msg.get("tool_call_id")
            for msg in step_1_ctx["messages"]
        )
        assert step_1_has_tool, "Agent node should see collect_info tool result"

        # Step 2 should have tool results from both transitions
        step_2_tool_messages = [
            msg
            for msg in step_2_ctx["messages"]
            if msg.get("role") == "tool" or msg.get("tool_call_id")
        ]
        assert len(step_2_tool_messages) >= 2, (
            f"End node should see at least 2 tool results, got {len(step_2_tool_messages)}"
        )

    @pytest.mark.asyncio
    async def test_context_messages_preserve_conversation_history(
        self, three_node_workflow: WorkflowGraph
    ):
        """Test that conversation history is preserved across node transitions.

        The context should accumulate:
        - System messages (updated per node)
        - Assistant messages (LLM responses)
        - Tool call messages and results
        """
        # Step 0 (Start node): call collect_info to transition to agent
        step_0_chunks = MockLLMService.create_function_call_chunks(
            function_name="collect_info",
            arguments={},
            tool_call_id="call_transition_1",
        )

        # Step 1 (Agent node): call end_call to transition to end
        step_1_chunks = MockLLMService.create_function_call_chunks(
            function_name="end_call",
            arguments={},
            tool_call_id="call_transition_2",
        )

        # Step 2 (End node): text response
        step_2_chunks = MockLLMService.create_text_chunks("Goodbye!")

        mock_steps = [step_0_chunks, step_1_chunks, step_2_chunks]

        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow,
            mock_steps=mock_steps,
        )

        # Get context at each step
        ctx_0 = llm.get_context_at_step(0)
        ctx_1 = llm.get_context_at_step(1)
        ctx_2 = llm.get_context_at_step(2)

        # Message count should increase as conversation progresses
        assert len(ctx_1["messages"]) > len(ctx_0["messages"]), (
            "Context at step 1 should have more messages than step 0"
        )

        assert len(ctx_2["messages"]) > len(ctx_1["messages"]), (
            "Context at step 2 should have more messages than step 1"
        )

        # Verify assistant messages are accumulated
        assistant_messages_at_step_2 = [
            msg for msg in ctx_2["messages"] if msg.get("role") == "assistant"
        ]
        assert len(assistant_messages_at_step_2) >= 2, (
            "Should have at least 2 assistant messages by step 2"
        )

    @pytest.mark.asyncio
    async def test_later_node_cannot_call_earlier_node_transition(
        self, three_node_workflow: WorkflowGraph
    ):
        """A node's functions replace the previous node's, as in Pipecat Flows.

        The agent node has no edge back to itself, so a repeated
        ``collect_info`` call from the agent node must not re-enter it.
        """
        mock_steps = [
            MockLLMService.create_function_call_chunks(
                function_name="collect_info", arguments={}, tool_call_id="call_enter"
            ),
            MockLLMService.create_function_call_chunks(
                function_name="collect_info", arguments={}, tool_call_id="call_stale"
            ),
            MockLLMService.create_function_call_chunks(
                function_name="end_call", arguments={}, tool_call_id="call_end"
            ),
            MockLLMService.create_text_chunks("Goodbye!"),
        ]

        llm, context = await run_pipeline_and_capture_context(
            workflow=three_node_workflow, mock_steps=mock_steps
        )

        stale_result = next(
            msg
            for msg in context.get_messages()
            if msg.get("tool_call_id") == "call_stale"
        )
        assert "not currently available" in stale_result["content"]
        assert "collect_info" not in llm._functions

    @pytest.mark.asyncio
    async def test_node_set_not_to_respond_immediately_waits_for_caller(
        self, three_node_workflow: WorkflowGraph
    ):
        """Entering a node with ``respond_immediately`` off starts no generation;
        the next one runs on the caller's next turn."""
        three_node_workflow.nodes["agent"].respond_immediately = False
        three_node_workflow.edges[
            0
        ].transition_speech = "What would you like to do next?"
        mock_steps = [
            MockLLMService.create_function_call_chunks(
                function_name="collect_info", arguments={}, tool_call_id="call_enter"
            ),
            MockLLMService.create_function_call_chunks(
                function_name="end_call", arguments={}, tool_call_id="call_end"
            ),
            MockLLMService.create_text_chunks("Goodbye!"),
        ]
        steps_after_entry: list[int] = []
        drivers: list[asyncio.Task] = []

        async def on_ready(engine: PipecatEngine) -> None:
            async def drive() -> None:
                await engine.set_node(engine.active_agent.workflow.start_node_id)
                await engine.active_agent.llm.queue_frame(
                    LLMContextFrame(engine.context)
                )
                async with asyncio.timeout(2):
                    while engine.active_agent.current_node.id == "start":
                        await asyncio.sleep(0.01)
                await asyncio.sleep(0.3)
                steps_after_entry.append(engine.active_agent.llm.get_current_step())
                if engine.active_agent.current_node.id == "agent":
                    # Stand-in for the caller's next turn.
                    await engine.active_agent.llm.queue_frame(
                        LLMContextFrame(engine.context)
                    )

            drivers.append(asyncio.create_task(drive()))

        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow, mock_steps=mock_steps, on_ready=on_ready
        )
        await asyncio.gather(*drivers)

        assert steps_after_entry == [1]
        assert llm.get_current_step() == 3
        assert AGENT_SYSTEM_PROMPT in llm.get_system_prompt_at_step(1)

    @pytest.mark.asyncio
    async def test_wait_mode_generates_when_transition_speech_is_not_queued(
        self, three_node_workflow: WorkflowGraph
    ):
        three_node_workflow.nodes["agent"].respond_immediately = False
        mock_steps = [
            MockLLMService.create_function_call_chunks(
                function_name="collect_info", arguments={}, tool_call_id="call_enter"
            ),
            MockLLMService.create_function_call_chunks(
                function_name="end_call", arguments={}, tool_call_id="call_end"
            ),
            MockLLMService.create_text_chunks("Goodbye!"),
        ]
        llm, _ = await run_pipeline_and_capture_context(
            workflow=three_node_workflow, mock_steps=mock_steps
        )

        assert llm.get_current_step() == 3
