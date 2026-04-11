# VitaBench

This example adapts VitaBench into a slime training environment in the same spirit as `examples/tau-bench`.

## What It Provides

- `generate_with_vita.py`: custom slime generate function that runs a full VitaBench interaction
- `prepare_vita_prompt_data.py`: helper that turns Vita task ids into a jsonl prompt dataset

## How It Works

The rollout model is used as the Vita agent. For each prompt sample:

1. slime reads a `task_id`
2. the custom generate function loads the corresponding Vita task
3. it builds a Vita environment and user simulator
4. the trainable agent talks to the user and calls Vita tools through the existing orchestrator
5. the resulting trajectory is evaluated with Vita's evaluator
6. the trajectory is converted into a slime `Sample`

## Setup

Make sure the Vita source is importable and its model config is available:

```bash
pip install -e /path/to/slime/vitabench
export PYTHONPATH=/path/to/slime/examples/vitabench:/path/to/slime/vitabench/src:$PYTHONPATH
export VITA_MODEL_CONFIG_PATH=/path/to/slime/vitabench/src/vita/models.yaml
```

You also need to configure which Vita models are used for:

- `VITA_USER_MODEL`: the user simulator model name from `models.yaml`
- `VITA_EVALUATOR_MODEL`: the evaluator model name from `models.yaml`

Optional runtime knobs:

- `VITA_DOMAIN`: domain to train on, default `ota`
- `VITA_TASK_SET_NAME`: task set to load, default follows `VITA_DOMAIN`
- `VITA_LANGUAGE`: Vita language
- `VITA_MAX_STEPS`: default `30`
- `VITA_MAX_ERRORS`: default `10`
- `VITA_EVALUATION_TYPE`: default `trajectory`
- `VITA_TOOL_CALL_PARSER`: default `qwen25`

## Prepare Prompt Data

```bash
python examples/vitabench/prepare_vita_prompt_data.py \
  --task-set-name ota \
  --output /tmp/vita_ota_train.jsonl
```

The generated dataset looks like:

```json
{"task_id": "1"}
{"task_id": "2"}
```

## Training Hook

Use the custom generate function in your slime launch command:

```bash
--prompt-data /tmp/vita_ota_train.jsonl \
--input-key task_id \
--custom-generate-function-path generate_with_vita.generate
```

This integration currently targets the same use case as tau-bench training:

- multi-turn agent training
- tool-use trajectories
- reward produced during custom generation

It does not yet implement partial rollout support.

## Smoke Test

You can run a self-contained smoke test that verifies the Vita rollout adapter
without real SGLang, Ray, or external APIs:

```bash
python examples/vitabench/smoke_test_vita_rollout.py
```

It checks the core path:

- load a Vita task
- build the Vita environment
- execute a mocked agent rollout through the orchestrator
- perform a real Vita tool call
- convert the trajectory into a slime `Sample`
