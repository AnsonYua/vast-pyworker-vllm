# Custom vLLM PyWorker for Vast Serverless

This worker follows Vast's custom PyWorker flow:

- [Creating Custom PyWorkers](https://docs.vast.ai/documentation/serverless/creating-new-pyworkers)
- [vLLM Serverless](https://docs.vast.ai/documentation/serverless/vllm)

## What this worker does

- Exposes `/v1/completions`
- Exposes `/v1/chat/completions`
- Accepts either:
  - raw OpenAI-style JSON bodies
  - or Vast prebuilt-template style bodies with `{"input": ...}`
- Uses vLLM log lines to mark workers as:
  - loading
  - ready
  - errored

## Recommended model

For uncensored Qwen on Vast vLLM, use a Transformers/safetensors repo, not the original GGUF repo.

Recommended starting point:

```text
nDimensional/Qwen3.5-9B-Uncensored-Safetensors
```

Alternative lighter model:

```text
DreamFast/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Safetensor-Benchmark
```

## Recommended environment variables

```text
PYWORKER_REPO=https://github.com/<you>/<repo>
HF_TOKEN=<your-huggingface-read-token>
MODEL_NAME=nDimensional/Qwen3.5-9B-Uncensored-Safetensors
MODEL_LOG=/var/log/portal/vllm.log
MODEL_SERVER_PORT=18000
VLLM_ARGS=--max-model-len 4096 --gpu-memory-utilization 0.80 --download-dir /workspace/models --host 127.0.0.1 --port 18000 --default-chat-template-kwargs '{"enable_thinking": false}'
```

## Template shape

Use the stock Vast vLLM serverless startup shape:

```bash
export PORTAL_CONFIG="localhost:18000:18000:/docs:vLLM API|localhost:28265:28265:/:Ray Dashboard";
export VLLM_MODEL="$MODEL_NAME";
export RAY_ARGS="--head";
export USE_ALL_GPUS=true;
export BACKEND=openai;
export MODEL_LOG="${MODEL_LOG:-/var/log/portal/vllm.log}";
export MODEL_SERVER_URL="http://127.0.0.1:18000";
export MODEL_HEALTH_ENDPOINT="${MODEL_SERVER_URL}/health";
export HF_TOKEN="${HF_TOKEN:-1}"

entrypoint.sh &

echo "Waiting for initial setup";
sleep 5;

bootstrap_script=https://raw.githubusercontent.com/vast-ai/pyworker/refs/heads/main/start_server.sh;
curl -L "$bootstrap_script" | bash;
```

## Why this is useful

This lets Vast's autoscaler key off real vLLM log lines instead of treating a long startup as a generic stuck worker. That makes it much easier to separate:

- image pull time
- model download time
- successful model load
- actual vLLM model initialization failures
