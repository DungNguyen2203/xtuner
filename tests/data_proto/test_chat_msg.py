# Copyright (c) OpenMMLab. All rights reserved.
import pytest

from xtuner.v1.data_proto.messages.chat import ChatMsg
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP


@pytest.mark.parametrize("template", ["qwen3", "llama3"])
@pytest.mark.parametrize("content", ["Hello!", "Hello!\n", "Hello!\n\n", ""])
def test_empty_tool_calls_preserve_assistant_content(template, content):
    chat_template = CHAT_TEMPLATE_MAP[template]
    expected = ChatMsg(role="assistant", content=content).get_prompt(chat_template)
    for calls in (None, []):
        assert ChatMsg(role="assistant", content=content, tool_calls=calls).get_prompt(chat_template) == expected


def test_nonempty_tool_calls_keep_separator():
    calls = [{"function": {"name": "lookup", "arguments": "{}"}}]
    message = ChatMsg(role="assistant", content="Checking", tool_calls=calls)
    assert message.get_prompt(CHAT_TEMPLATE_MAP["qwen3"]) == (
        'Checking\n<tool_call>\n{"name": "lookup", "arguments": {}}\n</tool_call><|im_end|>'
    )
