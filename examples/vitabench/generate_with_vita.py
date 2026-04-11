"""
VitaBench integration for slime training.

This module mirrors the tau-bench training example, but uses VitaBench's
environment, task loader, user simulator, and evaluator to produce training
samples for slime.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slime.rollout.sglang_rollout import GenerateState
from slime.utils.http_utils import post
from slime.utils.types import Sample


logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parents[2]
VITABENCH_SRC = REPO_ROOT / "vitabench" / "src"
if str(VITABENCH_SRC) not in sys.path:
    sys.path.insert(0, str(VITABENCH_SRC))


try:
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.managers.io_struct import Function, Tool as SGLangTool
    from vita.agent.base import LocalAgent, ValidAgentInputMessage, is_valid_agent_history_message
    from vita.agent.llm_agent import LLMAgentState
    from vita.data_model.message import (
        AssistantMessage,
        Message,
        MultiToolMessage,
        SystemMessage,
        ToolCall,
    )
    from vita.data_model.simulation import SimulationRun, TerminationReason
    from vita.data_model.tasks import Task
    from vita.environment.environment import Environment, get_cross_environment
    from vita.evaluator.evaluator import evaluate_simulation
    from vita.orchestrator.orchestrator import Orchestrator
    from vita.registry import registry
    from vita.run import _clear_global_state
    from vita.utils.llm_utils import format_messages, resolve_model_and_kwargs
except ImportError as exc:
    raise RuntimeError(
        "Failed to import VitaBench training dependencies. Make sure the VitaBench "
        "requirements are installed and that vitabench/src is on PYTHONPATH."
    ) from exc


DEFAULT_VITA_DOMAIN = os.environ.get("VITA_DOMAIN", "ota")
DEFAULT_VITA_TASK_SET = os.environ.get("VITA_TASK_SET_NAME") or DEFAULT_VITA_DOMAIN
DEFAULT_VITA_LANGUAGE = os.environ.get("VITA_LANGUAGE")
DEFAULT_VITA_USER_MODEL = os.environ.get("VITA_USER_MODEL", "default")
DEFAULT_VITA_EVALUATOR_MODEL = os.environ.get("VITA_EVALUATOR_MODEL", "default")
DEFAULT_VITA_EVALUATION_TYPE = os.environ.get("VITA_EVALUATION_TYPE", "trajectory")
DEFAULT_VITA_USER_IMPL = os.environ.get("VITA_USER_IMPL", "user_simulator")
DEFAULT_VITA_MAX_STEPS = int(os.environ.get("VITA_MAX_STEPS", "30"))
DEFAULT_VITA_MAX_ERRORS = int(os.environ.get("VITA_MAX_ERRORS", "10"))
DEFAULT_TOOL_CALL_PARSER = os.environ.get("VITA_TOOL_CALL_PARSER", "qwen25")


TASK_CACHE: dict[tuple[str, str | None], dict[str, Task]] = {}


@dataclass
class InteractionResult:
    sample: Sample
    simulation: SimulationRun


def _load_tasks(task_set_name: str, language: str | None) -> dict[str, Task]:
    cache_key = (task_set_name, language)
    if cache_key in TASK_CACHE:
        return TASK_CACHE[cache_key]

    loader_name = "cross_domain" if "," in task_set_name else task_set_name
    task_loader = registry.get_tasks_loader(loader_name)
    tasks = task_loader(language)
    task_map = {task.id: task for task in tasks}
    TASK_CACHE[cache_key] = task_map
    return task_map


def _get_task(task_id: str, task_set_name: str, language: str | None) -> Task:
    task_map = _load_tasks(task_set_name, language)
    if task_id not in task_map:
        raise KeyError(f"Task id '{task_id}' not found in task set '{task_set_name}'.")
    return copy.deepcopy(task_map[task_id])


def _build_environment(domain: str, task: Task, language: str | None) -> Environment:
    if "," in domain:
        return get_cross_environment(domain, copy.deepcopy(task.environment), language)
    environment_constructor = registry.get_env_constructor(domain)
    return environment_constructor(copy.deepcopy(task.environment), language)


def _parse_tool_calls(response: str, tools: list[dict[str, Any]], parser_name: str) -> tuple[str, list[dict[str, Any]]]:
    tools_list = [
        SGLangTool(
            function=Function(
                name=tool["function"]["name"],
                description=tool["function"]["description"],
                parameters=tool["function"]["parameters"],
            ),
            type=tool["type"],
        )
        for tool in tools
    ]
    parser = FunctionCallParser(tools=tools_list, tool_call_parser=parser_name)
    normal_text, calls = parser.parse_non_stream(response)
    return normal_text, [call.model_dump() for call in calls]


class TrainableVitaAgent(LocalAgent[LLMAgentState]):
    """A VitaBench agent that queries the slime rollout model through SGLang."""

    RAW_DATA_SOURCE = "slime_vita_trainable_agent"

    def __init__(
        self,
        tools,
        domain_policy: str,
        rollout_args,
        sampling_params: dict[str, Any],
        tool_call_parser: str = DEFAULT_TOOL_CALL_PARSER,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.rollout_args = rollout_args
        self.sampling_params = sampling_params
        self.tool_call_parser = tool_call_parser
        self.tools_info = [tool.openai_schema for tool in tools]

    @property
    def system_prompt(self) -> str:
        return self.domain_policy

    def get_init_state(self, message_history: list[Message] | None = None) -> LLMAgentState:
        if message_history is None:
            message_history = []
        assert all(is_valid_agent_history_message(m) for m in message_history), (
            "Message history must contain only AssistantMessage, UserMessage, or ToolMessage to Agent."
        )
        return LLMAgentState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=message_history,
        )

    async def _call_llm(self, text_input: str) -> dict[str, Any]:
        url = f"http://{self.rollout_args.sglang_router_ip}:{self.rollout_args.sglang_router_port}/generate"
        payload = {"text": text_input, "sampling_params": self.sampling_params}
        return await post(url, payload)

    async def _generate_next_message_async(
        self,
        message: ValidAgentInputMessage,
        state: LLMAgentState,
    ) -> tuple[AssistantMessage, LLMAgentState]:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

        state_for_prompt = state.system_messages + state.messages
        chat_messages = format_messages(state_for_prompt)
        prompt_text = GenerateState(self.rollout_args).tokenizer.apply_chat_template(
            chat_messages,
            tokenize=False,
            add_generation_prompt=True,
            tools=self.tools_info,
        )
        output = await self._call_llm(prompt_text)

        response_text = output["text"]
        if response_text.endswith("<|im_end|>"):
            response_text = response_text[: -len("<|im_end|>")]

        finish_type = output["meta_info"]["finish_reason"]["type"]
        if finish_type == "abort":
            assistant_message = AssistantMessage(
                role="assistant",
                content=None,
                raw_data={"source": self.RAW_DATA_SOURCE, "response_text": response_text, "meta_info": output["meta_info"]},
            )
            return assistant_message, state

        try:
            normal_text, calls = _parse_tool_calls(response_text, self.tools_info, self.tool_call_parser)
        except Exception:
            logger.exception("Failed to parse Vita agent tool calls.")
            assistant_message = AssistantMessage(
                role="assistant",
                content=None,
                raw_data={"source": self.RAW_DATA_SOURCE, "response_text": response_text, "meta_info": output["meta_info"]},
            )
            return assistant_message, state

        tool_calls = None
        if calls:
            tool_calls = []
            for idx, call in enumerate(calls):
                try:
                    arguments = json.loads(call["parameters"])
                except json.JSONDecodeError:
                    logger.exception("Failed to decode Vita tool call parameters.")
                    assistant_message = AssistantMessage(
                        role="assistant",
                        content=None,
                        raw_data={"source": self.RAW_DATA_SOURCE, "response_text": response_text, "meta_info": output["meta_info"]},
                    )
                    return assistant_message, state
                tool_calls.append(
                    ToolCall(
                        id=f"call_{idx}_{call['name']}",
                        name=call["name"],
                        arguments=arguments,
                        requestor="assistant",
                    )
                )

        content = normal_text if normal_text.strip() else None
        assistant_message = AssistantMessage(
            role="assistant",
            content=content,
            tool_calls=tool_calls,
            raw_data={"source": self.RAW_DATA_SOURCE, "response_text": response_text, "meta_info": output["meta_info"]},
        )
        state.messages.append(assistant_message)
        return assistant_message, state

    def generate_next_message(
        self,
        message: ValidAgentInputMessage,
        state: LLMAgentState,
    ) -> tuple[AssistantMessage, LLMAgentState]:
        return asyncio.run(self._generate_next_message_async(message, state))


def _is_generated_agent_message(message: Message) -> bool:
    return isinstance(message, AssistantMessage) and bool(message.raw_data) and (
        message.raw_data.get("source") == TrainableVitaAgent.RAW_DATA_SOURCE
    )


def _assistant_message_to_text(message: AssistantMessage) -> str:
    if message.raw_data and message.raw_data.get("response_text"):
        return message.raw_data["response_text"]
    if message.content:
        return message.content
    if message.tool_calls:
        return json.dumps(
            [{"name": tool_call.name, "arguments": tool_call.arguments} for tool_call in message.tool_calls],
            ensure_ascii=False,
        )
    return ""


def _token_delta(tokenizer, tools_info: list[dict[str, Any]], messages: list[dict[str, Any]]) -> tuple[list[int], list[int]]:
    curr = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False, tools=tools_info)
    if messages[-1]["role"] == "assistant":
        prev = tokenizer.apply_chat_template(
            messages[:-1],
            add_generation_prompt=True,
            tokenize=False,
            tools=tools_info,
        )
        new_tokens = tokenizer.encode(curr[len(prev) :], add_special_tokens=False)
        return new_tokens, [1] * len(new_tokens)

    prev = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=False, tokenize=False, tools=tools_info)
    new_tokens = tokenizer.encode(curr[len(prev) :], add_special_tokens=False)
    return new_tokens, [0] * len(new_tokens)


def _simulation_to_sample(
    rollout_args,
    task: Task,
    system_prompt: str,
    tools_info: list[dict[str, Any]],
    simulation: SimulationRun,
) -> Sample:
    tokenizer = GenerateState(rollout_args).tokenizer

    generated_indices = [idx for idx, message in enumerate(simulation.messages) if _is_generated_agent_message(message)]
    first_generated_idx = generated_indices[0] if generated_indices else len(simulation.messages)

    prefix_messages = [SystemMessage(role="system", content=system_prompt)]
    prefix_messages.extend(simulation.messages[:first_generated_idx])
    prefix_chat_messages = format_messages(prefix_messages)
    prompt_text = tokenizer.apply_chat_template(
        prefix_chat_messages,
        tokenize=False,
        add_generation_prompt=True,
        tools=tools_info,
    )
    prompt_token_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    running_messages = prefix_chat_messages.copy()
    response_token_ids: list[int] = []
    loss_mask: list[int] = []
    response_parts: list[str] = []

    for message in simulation.messages[first_generated_idx:]:
        formatted_message = format_messages([message])[0]
        running_messages.append(formatted_message)
        new_tokens, new_mask = _token_delta(tokenizer, tools_info, running_messages)
        if isinstance(message, AssistantMessage) and _is_generated_agent_message(message):
            loss_mask.extend(new_mask)
            response_parts.append(_assistant_message_to_text(message))
        else:
            loss_mask.extend([0] * len(new_tokens))
        response_token_ids.extend(new_tokens)

    termination_reason = simulation.termination_reason
    if termination_reason == TerminationReason.MAX_STEPS:
        status = Sample.Status.TRUNCATED
    elif termination_reason in {TerminationReason.TOO_MANY_ERRORS, TerminationReason.INVALID_AGENT_MESSAGE}:
        status = Sample.Status.ABORTED
    else:
        status = Sample.Status.COMPLETED

    reward = simulation.reward_info.reward if simulation.reward_info is not None else 0.0
    metadata = {
        "task_id": task.id,
        "domain": task.domain,
        "termination_reason": termination_reason.value if hasattr(termination_reason, "value") else str(termination_reason),
        "reward_info": simulation.reward_info.model_dump() if simulation.reward_info is not None else None,
    }

    return Sample(
        prompt=prompt_text,
        tokens=prompt_token_ids + response_token_ids,
        response="".join(response_parts),
        response_length=len(response_token_ids),
        reward=reward,
        loss_mask=loss_mask,
        status=status,
        metadata=metadata,
    )


def _run_vita_interaction(
    rollout_args,
    task: Task,
    sampling_params: dict[str, Any],
    evaluation: bool = False,
) -> InteractionResult:
    _clear_global_state()

    domain = os.environ.get("VITA_DOMAIN", task.domain or DEFAULT_VITA_DOMAIN)
    language = os.environ.get("VITA_LANGUAGE", DEFAULT_VITA_LANGUAGE)
    max_steps = int(os.environ.get("VITA_MAX_STEPS", str(DEFAULT_VITA_MAX_STEPS)))
    max_errors = int(os.environ.get("VITA_MAX_ERRORS", str(DEFAULT_VITA_MAX_ERRORS)))
    user_impl = os.environ.get("VITA_USER_IMPL", DEFAULT_VITA_USER_IMPL)
    user_model = os.environ.get("VITA_USER_MODEL", DEFAULT_VITA_USER_MODEL)
    evaluator_model = os.environ.get("VITA_EVALUATOR_MODEL", DEFAULT_VITA_EVALUATOR_MODEL)
    evaluation_type = os.environ.get("VITA_EVALUATION_TYPE", DEFAULT_VITA_EVALUATION_TYPE)

    environment = _build_environment(domain, task, language)
    tools_info = [tool.openai_schema for tool in environment.get_tools()]

    agent = TrainableVitaAgent(
        tools=environment.get_tools(),
        domain_policy=environment.get_policy(),
        rollout_args=rollout_args,
        sampling_params=sampling_params,
    )

    UserConstructor = registry.get_user_constructor(user_impl)
    user_model, user_kwargs = resolve_model_and_kwargs(user_model, None)
    evaluator_model, evaluator_kwargs = resolve_model_and_kwargs(evaluator_model, None)
    user = UserConstructor(
        persona=str(task.user_scenario.user_profile),
        instructions=str(task.instructions),
        llm=user_model,
        llm_args=user_kwargs,
        language=language,
    )

    orchestrator = Orchestrator(
        domain=domain,
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=max_steps,
        max_errors=max_errors,
        seed=None,
        solo_mode=False,
        language=language,
    )
    simulation = orchestrator.run()
    simulation.reward_info = evaluate_simulation(
        simulation=simulation,
        task=task,
        evaluation_type=evaluation_type,
        domain=domain,
        llm_evaluator=evaluator_model,
        llm_args_evaluator=evaluator_kwargs,
        language=language,
    )
    sample = _simulation_to_sample(
        rollout_args=rollout_args,
        task=task,
        system_prompt=environment.get_policy(),
        tools_info=tools_info,
        simulation=simulation,
    )
    return InteractionResult(sample=sample, simulation=simulation)


async def generate(args: dict[str, Any], sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False) -> Sample:
    """
    Run one VitaBench task in the slime rollout loop.

    Expected prompt dataset format:
    {"task_id": "<vita task id>"}
    """
    assert not args.partial_rollout, "Partial rollout is not supported for VitaBench interactions."

    task_id = str(sample.prompt).strip()
    task_set_name = os.environ.get("VITA_TASK_SET_NAME", DEFAULT_VITA_TASK_SET)
    language = os.environ.get("VITA_LANGUAGE", DEFAULT_VITA_LANGUAGE)
    task = _get_task(task_id=task_id, task_set_name=task_set_name, language=language)

    interaction = await asyncio.to_thread(_run_vita_interaction, args, task, sampling_params, evaluation)
    result_sample = interaction.sample
    result_sample.index = sample.index
    result_sample.group_index = sample.group_index
    result_sample.metadata["simulation"] = interaction.simulation.model_dump()
    return result_sample
