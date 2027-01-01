"""A placed call gets through a recorded menu by pressing keys."""

import pytest
from pipecat.tests import MockLLMService

from api.tests.test_silence_is_the_models_turn import notes, scripted, text

OPENING = "AI assistant of Cedar Lane. This call is recorded."
MENU = "For bookings press one, for anything else press two."


def press(keys):
    return MockLLMService.create_function_call_chunks(
        "press_keys", {"keys": keys}, "k1"
    )


async def menu_call(steps, direction="outbound"):
    call = scripted(steps)
    call.engine._call_context_vars["direction"] = direction
    call.engine.active_agent.workflow.nodes["talk"].greeting = OPENING
    call.pressed, call.tools = [], []
    generate = call.model.get_chat_completions

    async def record(context):
        call.tools.append([tool.name for tool in context.tools.standard_tools])
        return await generate(context)

    async def write_dtmf(frame):
        call.pressed.append("".join(button.value for button in frame.buttons))

    call.model.get_chat_completions = record
    call.transport.output().write_dtmf = write_dtmf

    async def menu(call):
        await call.hears(MENU)

    context = await call.run(menu)
    return call, context


def results(call):
    return [
        str(m.get("content"))
        for m in call.context.get_messages()
        if m.get("role") == "tool"
    ]


@pytest.mark.asyncio
async def test_keys_are_pressed_recorded_and_the_next_turn_waits_for_the_line():
    call, context = await menu_call(
        [text(""), press("1#"), text(""), text("Hello, is anyone there?")]
    )

    assert "press_keys" in call.tools[0]
    assert call.pressed == ["1#"]
    assert context["keys_pressed"] == ["1#"]
    assert OPENING in results(call)[0] and "not heard" in results(call)[0]
    # Pressing asks for no reply: the next request is the silence after it.
    assert notes(call.asked[2])


@pytest.mark.asyncio
async def test_what_is_no_key_is_not_pressed():
    call, context = await menu_call([text(""), press("one"), text("")])

    assert call.pressed == []
    assert "keys_pressed" not in context
    assert "Only 0-9" in results(call)[0]


@pytest.mark.asyncio
async def test_a_call_that_was_not_placed_has_no_keys():
    call, _ = await menu_call([text(""), text("")], direction="inbound")

    assert call.tools and all("press_keys" not in tools for tools in call.tools)
