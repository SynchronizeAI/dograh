"""Recover spoken tool calls from Claude streams through Pipecat's native tool_use parser."""

import json
from types import SimpleNamespace as NS

from api.services.pipecat.spoken_tool_calls import SpokenToolCallMixin


def _tool_events(index, call):
    block = NS(type="tool_use", id=call.tool_call_id, name=call.function_name, input={})
    delta = NS(type="input_json_delta", partial_json=json.dumps(call.arguments))
    yield NS(type="content_block_start", index=index, content_block=block)
    yield NS(type="content_block_delta", index=index, delta=delta)
    yield NS(type="content_block_stop", index=index)


class AnthropicSpokenToolCallMixin(SpokenToolCallMixin):
    async def _process_context(self, context):
        self._spoken_tool_context = context
        await super()._process_context(context)

    async def _create_message_stream(self, api_call, params):
        stream = await super()._create_message_stream(api_call, params)
        self._spoken_tool_generation = self._tool_response_generation
        return self._guard_message_stream(stream)

    async def _guard_message_stream(self, stream):
        context = self._spoken_tool_context
        guard = self._new_spoken_tool_guard(context.tools)
        native, max_index, text_index = set(), -1, None
        try:
            async for e in stream:
                if e.type == "content_block_start":
                    max_index = max(max_index, e.index)
                    if e.content_block.type == "tool_use":
                        native.add(e.content_block.name)
                elif e.type == "content_block_delta" and hasattr(e.delta, "text"):
                    text_index = e.index
                    text = guard.feed(e.delta.text)
                    if not text:
                        continue
                    e = e.model_copy(
                        update={"delta": e.delta.model_copy(update={"text": text})}
                    )
                if e.type == "message_delta":
                    tail = guard.finish()
                    if tail and text_index is not None:
                        yield NS(
                            type="content_block_delta",
                            index=text_index,
                            delta=NS(type="text_delta", text=tail),
                        )
                    calls = self._recover_spoken_tool_calls(
                        guard,
                        context=context,
                        advertised=context.tools,
                        tool_choice=context.tool_choice,
                        generation=self._spoken_tool_generation,
                        native_names=native,
                        completed=e.delta.stop_reason in ("end_turn", "tool_use"),
                    )
                    for index, call in enumerate(calls, max_index + 1):
                        for item in _tool_events(index, call):
                            yield item
                    if calls:
                        delta = e.delta.model_copy(update={"stop_reason": "tool_use"})
                        e = e.model_copy(update={"delta": delta})
                yield e
        finally:
            await (getattr(stream, "close", None) or stream.aclose)()
