"""A call whose line can press keys gets through a recorded menu."""

import pytest
from pipecat.tests import MockLLMService

from api.tests.test_silence_is_the_models_turn import notes, scripted, text

OPENING = "AI assistant of Cedar Lane. This call is recorded."
MENU = "For bookings press one, for anything else press two."


def press(keys):
    return MockLLMService.create_function_call_chunks(
        "press_keys", {"keys": keys}, "k1"
    )


async def menu_call(steps, said="true", line=True, confirmed=True):
    call = scripted(steps)
    if said is not None:
        call.engine._call_context_vars["can_press_keys"] = said
    call.engine.active_agent.workflow.nodes["talk"].greeting = OPENING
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
    assert OPENING in results(call)[0] and "has not heard" in results(call)[0]
    # Pressing asks for no reply: the next request is the silence after it.
    assert notes(call.asked[2])


@pytest.mark.asyncio
async def test_what_is_no_key_is_not_pressed():
    call, context = await menu_call([text(""), press("one"), text("")])

    assert call.pressed == []
    assert "Only 0-9" in results(call)[0]


@pytest.mark.asyncio
async def test_keys_the_line_did_not_confirm_are_not_claimed():
    call, _ = await menu_call([text(""), press("1"), text("")], confirmed=False)

    assert "not_sent" in results(call)[0] and OPENING not in results(call)[0]
    # The model is asked at once, with that answer in view.
    assert "not_sent" in str(call.asked[2])


@pytest.mark.asyncio
@pytest.mark.parametrize("given", [{"said": None}, {"said": "false"}, {"line": False}])
async def test_no_keys_unless_the_call_says_its_line_can_press(given):
    call, _ = await menu_call([text(""), text("")], **given)

    assert call.tools and all("press_keys" not in tools for tools in call.tools)
