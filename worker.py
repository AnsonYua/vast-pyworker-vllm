import json
import os
import random
from typing import Any

from vastai import BenchmarkConfig, HandlerConfig, LogActionConfig, Worker, WorkerConfig


MODEL_SERVER_URL = "http://127.0.0.1"
MODEL_SERVER_PORT = int(os.environ.get("MODEL_SERVER_PORT", "18000"))
MODEL_HEALTHCHECK_URL = f"{MODEL_SERVER_URL}:{MODEL_SERVER_PORT}/health"
MODEL_LOG_FILE = os.environ.get("MODEL_LOG", "/var/log/portal/vllm.log")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B")

# Prefix-based matches, following Vast's docs.
MODEL_LOAD_LOG_MSG = [
    "INFO:     Application startup complete.",
    "Application startup complete.",
]
MODEL_ERROR_LOG_MSGS = [
    "RuntimeError: Engine",
    "Traceback (most recent call last):",
    "INFO exited: vllm",
    "ValueError:",
    "ERROR",
]
MODEL_INFO_LOG_MSGS = [
    '"message":"Download',
    "Pulling from",
    "Download complete",
]

WORD_LIST = (
    "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
    "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu"
).split()


def unwrap_payload(body: dict[str, Any]) -> dict[str, Any]:
    """Accept either raw OpenAI-style JSON or Vast prebuilt-template {'input': ...}."""
    if not isinstance(body, dict):
        raise ValueError("Expected a JSON object body")

    payload = body.get("input", body)
    if not isinstance(payload, dict):
        raise ValueError("Expected 'input' to be a JSON object")

    if "model" not in payload:
        payload["model"] = MODEL_NAME
    return payload


def estimate_workload(payload: dict[str, Any]) -> float:
    max_tokens = int(payload.get("max_tokens", 256) or 256)

    # Rough prompt sizing. Autoscaling only needs a stable proxy, not exact tokenization.
    prompt = payload.get("prompt", "")
    messages = payload.get("messages", [])
    prompt_words = len(str(prompt).split())
    for message in messages if isinstance(messages, list) else []:
        prompt_words += len(str(message.get("content", "")).split())

    return float(max_tokens + max(1, prompt_words))


def completions_benchmark_generator() -> dict[str, Any]:
    prompt = " ".join(random.choices(WORD_LIST, k=250))
    return {
        "model": MODEL_NAME,
        "prompt": prompt,
        "temperature": 0.7,
        "max_tokens": 256,
    }


def chat_benchmark_generator() -> dict[str, Any]:
    prompt = " ".join(random.choices(WORD_LIST, k=180))
    return {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 256,
    }


worker_config = WorkerConfig(
    model_server_url=MODEL_SERVER_URL,
    model_server_port=MODEL_SERVER_PORT,
    model_log_file=MODEL_LOG_FILE,
    model_healthcheck_url=MODEL_HEALTHCHECK_URL,
    handlers=[
        HandlerConfig(
            route="/v1/completions",
            allow_parallel_requests=True,
            max_queue_time=60.0,
            request_parser=unwrap_payload,
            workload_calculator=estimate_workload,
            benchmark_config=BenchmarkConfig(
                generator=completions_benchmark_generator,
                runs=8,
                concurrency=10,
            ),
        ),
        HandlerConfig(
            route="/v1/chat/completions",
            allow_parallel_requests=True,
            max_queue_time=60.0,
            request_parser=unwrap_payload,
            workload_calculator=estimate_workload,
            benchmark_config=BenchmarkConfig(
                generator=chat_benchmark_generator,
                runs=6,
                concurrency=6,
            ),
        ),
    ],
    log_action_config=LogActionConfig(
        on_load=MODEL_LOAD_LOG_MSG,
        on_error=MODEL_ERROR_LOG_MSGS,
        on_info=MODEL_INFO_LOG_MSGS,
    ),
)


if __name__ == "__main__":
    Worker(worker_config).run()
