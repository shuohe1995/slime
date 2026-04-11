"""
Smoke test for the VitaBench rollout adapter.

This test does not require real SGLang, Ray, or external LLM APIs. It injects
minimal mocks around `generate_with_vita.py` and verifies that the core path

task load -> Vita environment -> orchestrator -> tool call -> Sample conversion

still works end-to-end.
"""

from __future__ import annotations

import argparse
import enum
import importlib.util
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "examples" / "vitabench" / "generate_with_vita.py"


def install_slime_stubs():
    sys.modules["slime"] = types.ModuleType("slime")
    sys.modules["slime.rollout"] = types.ModuleType("slime.rollout")
    sys.modules["slime.utils"] = types.ModuleType("slime.utils")

    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, tools=None):
            parts = []
            for message in messages:
                parts.append(f"{message.get('role')}:{message.get('content')}")
                if message.get("name"):
                    parts.append(f"name:{message['name']}")
            if add_generation_prompt:
                parts.append("assistant:")
            text = "\n".join(parts)
            if tokenize:
                return self.encode(text, add_special_tokens=False)
            return text

        def encode(self, text, add_special_tokens=False):
            return [ord(ch) % 251 for ch in text]

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}

    class FakeGenerateState:
        def __init__(self, args):
            self.tokenizer = FakeTokenizer()
            self.args = args

    rollout_mod = types.ModuleType("slime.rollout.sglang_rollout")
    rollout_mod.GenerateState = FakeGenerateState
    sys.modules["slime.rollout.sglang_rollout"] = rollout_mod

    async def fake_post(url, payload):
        text = payload["text"]
        if "tool:" in text:
            return {
                "text": "已查询到酒店信息，并完成说明。",
                "meta_info": {"finish_reason": {"type": "stop"}},
            }
        return {
            "text": 'CALL:get_ota_hotel_info:{"hotel_id":"S17557071510434562_H00001"}',
            "meta_info": {"finish_reason": {"type": "stop"}},
        }

    http_mod = types.ModuleType("slime.utils.http_utils")
    http_mod.post = fake_post
    sys.modules["slime.utils.http_utils"] = http_mod

    class SampleStatus(enum.Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"
        FAILED = "failed"

    @dataclass
    class Sample:
        Status = SampleStatus

        group_index: int | None = None
        index: int | None = None
        prompt: str | list = ""
        tokens: list[int] = field(default_factory=list)
        response: str = ""
        response_length: int = 0
        reward: float | dict | None = None
        loss_mask: list[int] | None = None
        status: SampleStatus = SampleStatus.PENDING
        metadata: dict = field(default_factory=dict)

    types_mod = types.ModuleType("slime.utils.types")
    types_mod.Sample = Sample
    sys.modules["slime.utils.types"] = types_mod
    return Sample


def install_sglang_stubs():
    sys.modules["sglang"] = types.ModuleType("sglang")
    sys.modules["sglang.srt"] = types.ModuleType("sglang.srt")
    sys.modules["sglang.srt.function_call"] = types.ModuleType("sglang.srt.function_call")
    sys.modules["sglang.srt.managers"] = types.ModuleType("sglang.srt.managers")

    class FakeCall:
        def __init__(self, name, parameters):
            self.name = name
            self.parameters = parameters

        def model_dump(self):
            return {"name": self.name, "parameters": self.parameters}

    class FunctionCallParser:
        def __init__(self, *args, **kwargs):
            pass

        def parse_non_stream(self, response):
            if response.startswith("CALL:"):
                _, name, params = response.split(":", 2)
                return "", [FakeCall(name, params)]
            return response, []

    parser_mod = types.ModuleType("sglang.srt.function_call.function_call_parser")
    parser_mod.FunctionCallParser = FunctionCallParser
    sys.modules["sglang.srt.function_call.function_call_parser"] = parser_mod

    class Function:
        def __init__(self, *args, **kwargs):
            pass

    class Tool:
        def __init__(self, *args, **kwargs):
            pass

    io_struct_mod = types.ModuleType("sglang.srt.managers.io_struct")
    io_struct_mod.Function = Function
    io_struct_mod.Tool = Tool
    sys.modules["sglang.srt.managers.io_struct"] = io_struct_mod


def load_generate_module():
    spec = importlib.util.spec_from_file_location("generate_with_vita", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["generate_with_vita"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def patch_vita_runtime(module):
    from vita.data_model.message import UserMessage
    from vita.user.base import BaseUser, STOP, UserState

    class ScriptedUser(BaseUser):
        def __init__(self, persona=None, instructions=None, llm=None, llm_args=None, language=None):
            super().__init__(instructions=instructions, llm=llm, llm_args=llm_args)
            self.persona = persona
            self.language = language

        def get_init_state(self, message_history=None):
            return UserState(system_messages=[], messages=message_history or [])

        def generate_next_message(self, message, state):
            state.messages.append(message)
            if getattr(message, "role", None) == "assistant" and getattr(message, "content", None) == "你好，请问需要什么服务？":
                user_message = UserMessage(role="user", content="请帮我查一下酒店信息。")
            elif getattr(message, "role", None) == "assistant":
                user_message = UserMessage(role="user", content=STOP)
            else:
                user_message = UserMessage(role="user", content="收到")
            state.messages.append(user_message)
            return user_message, state

        @classmethod
        def is_stop(cls, message):
            return message.content == STOP

    class RewardInfo:
        def __init__(self, reward):
            self.reward = reward

        def model_dump(self):
            return {"reward": self.reward}

    module.registry._users["scripted_user"] = ScriptedUser
    module.evaluate_simulation = lambda **kwargs: RewardInfo(1.0)
    module.os.environ["VITA_USER_IMPL"] = "scripted_user"
    module.os.environ["VITA_DOMAIN"] = "ota"
    module.os.environ["VITA_TASK_SET_NAME"] = "ota"
    module.os.environ["VITA_MAX_STEPS"] = "8"
    module.os.environ["VITA_MAX_ERRORS"] = "3"


def run_smoke_test(task_id: str):
    Sample = install_slime_stubs()
    install_sglang_stubs()
    module = load_generate_module()
    patch_vita_runtime(module)

    args = SimpleNamespace(
        partial_rollout=False,
        sglang_router_ip="127.0.0.1",
        sglang_router_port=30000,
    )
    task = module._get_task(task_id=task_id, task_set_name="ota", language=None)
    interaction = module._run_vita_interaction(
        rollout_args=args,
        task=task,
        sampling_params={"temperature": 0.0, "max_new_tokens": 256},
    )
    result = interaction.sample
    result.index = 0
    result.group_index = 0
    return result


def main():
    parser = argparse.ArgumentParser(description="Smoke test the VitaBench rollout adapter without real model servers.")
    parser.add_argument("--task-id", default="D0812006", help="Vita task id to use for the smoke test")
    args = parser.parse_args()

    result = run_smoke_test(args.task_id)

    print("ROLLOUT_OK")
    print(f"reward={result.reward}")
    print(f"status={result.status.value if hasattr(result.status, 'value') else result.status}")
    print(f"response_length={result.response_length}")
    print(f"loss_mask_len={len(result.loss_mask or [])}")
    print(f"termination_reason={result.metadata.get('termination_reason')}")
    print(f"response_preview={result.response[:120]}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
