"""A placed call gets through a recorded menu by pressing keys."""

import asyncio

import pytest
from pipecat.tests import MockLLMService
from pipecat.utils.enums import EndTaskReason

from api.tests.test_silence_is_the_models_turn import (
    end_call,
    notes,
    scripted,
    text,
)

OPENING = "AI assistant of Cedar Lane. This call is recorded."
MENU = "For bookings press one, for anything else press two."


def press(keys):
    return MockLLMService.create_function_call_chunks(
        "press_keys", {"keys": keys}, "k1"
    )


async def menu_call(
    steps, direction="outbound", line=True, confirmed=True, greeting=None
):
    call = scripted(steps)
    call.engine._call_context_vars["direction"] = direction
    node = call.engine.active_agent.workflow.nodes["talk"]
    node.greeting = OPENING
    if greeting:
        node.greeting_type, node.greeting_recording_id = "audio", greeting
    call.pressed, call.tools = [], []
    generate = call.model.get_chat_completions

    async def record(context):
        call.tools.append([tool.name for tool in context.tools.standard_tools])
        return await generate(context)

    async def send_dtmf(buttons, seconds):
        call.pressed.append("".join(button.value for button in buttons))
        return confirmed

    call.model.get_chat_completions = record
    call.transport.output().sends_dtmf = line
    call.transport.output().send_dtmf = send_dtmf
    call.engine.set_transport_output(call.transport.output())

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
async def test_keys_are_pressed_and_the_next_turn_waits_for_the_line():
    call, context = await menu_call(
        [text(""), press("1#"), text(""), text("Hello, is anyone there?")]
    )

    assert "press_keys" in call.tools[0]
    assert call.pressed == ["1#"]
    assert (
        OPENING in results(call)[0]
        and "has not heard who is calling" in results(call)[0]
    )
    # Pressing asks for no reply: the next request is the silence after it.
    assert notes(call.asked[2])
    # That request reads the press's answer.
    assert "has not heard who is calling" in str(call.asked[2])


@pytest.mark.asyncio
async def test_a_recorded_opening_is_stated_as_unheard_too():
    call, _ = await menu_call([text(""), press("1"), text("")], greeting="7")

    assert "has not heard who is calling" in results(call)[0]
    assert OPENING not in results(call)[0]


@pytest.mark.asyncio
async def test_what_is_no_key_is_not_pressed():
    call, context = await menu_call([text(""), press("one"), text("")])

    assert call.pressed == []
    assert "Only 0-9" in results(call)[0]


@pytest.mark.asyncio
async def test_keys_the_line_did_not_confirm_are_not_claimed():
    call, _ = await menu_call([text(""), press("1"), text("")], confirmed=False)

    assert "unconfirmed" in results(call)[0] and OPENING not in results(call)[0]
    # The model is asked at once, with that answer in view.
    assert "unconfirmed" in str(call.asked[2])


@pytest.mark.asyncio
@pytest.mark.parametrize("given", [{"direction": "inbound"}, {"line": False}])
async def test_no_keys_without_a_placed_call_on_a_line_that_presses(given):
    call, _ = await menu_call([text(""), text("")], **given)

    assert call.tools and all("press_keys" not in tools for tools in call.tools)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["hang up", "wish"])
async def test_a_call_that_ends_while_keys_are_unconfirmed_leaves_nothing_behind(ends):
    waiting = []

    async def unconfirmed(buttons, seconds):
        waiting.append(asyncio.current_task())
        # Shorter than the engine's wait, which is as long as this harness runs.
        await asyncio.sleep(2)
        return False

    call = scripted([text(""), press("1"), end_call("Goodbye."), text("")])
    call.engine._call_context_vars["direction"] = "outbound"
    output = call.transport.output()
    output.sends_dtmf, output.send_dtmf = True, unconfirmed
    call.engine.set_transport_output(output)

    async def menu(call):
        await call.hears(MENU)
        await call.until(lambda: waiting)
        if ends == "wish":
            await call.hears("Thank you, goodbye now.")
        else:
            await call.engine.end_call_with_reason(
                EndTaskReason.USER_HANGUP.value, abort_immediately=True
            )

    context = await call.run(menu)

    assert (
        context["call_status"]
        == (
            EndTaskReason.END_CALL if ends == "wish" else EndTaskReason.USER_HANGUP
        ).value
    )
    assert waiting[0].done()
