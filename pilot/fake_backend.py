"""Fake vLLM, ToT and heavy libraries for `run_game24_pilot.py --dry-run`.

Tests the measuring tool without a GPU. Only numpy and sympy must be real, since
the authors' code uses them to check answers. The numbers it produces mean nothing.
"""
import hashlib
import os
import sys
import time
import types

BY_ROUND = os.environ.get("FAKE_BY_ROUND") == "1"
GOOD = "(6 - 4) * (4 + 8) = 24"
BAD = "(6 + 4) * (4 + 8) = 24"
STEPS = "**Response** Step1: 4 + 8 = 12 (left: 4 6 12) Step2: 6 - 4 = 2 (left: 2 12) Step3: 2 * 12 = 24 (left: 24)"


def digest(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


class Completion:
    def __init__(self, text, finish_reason):
        self.text = text
        self.token_ids = text.split()
        self.finish_reason = finish_reason


class RequestOutput:
    def __init__(self, prompt, text, finish_reason):
        self.prompt_token_ids = prompt.split()
        self.outputs = [Completion(text, finish_reason)]


class Metric:
    def __init__(self, name, value):
        self.name = name
        self.value = value


class SamplingParams:
    def __init__(self, temperature=1.0, top_p=1.0, max_tokens=16):
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens


class LLM:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.preemptions = self.policy_calls = self.judge_calls = 0

    def get_tokenizer(self):
        return types.SimpleNamespace(apply_chat_template=lambda messages, **_: f"<user>{messages[0]['content']}<assistant>")

    def get_metrics(self):
        return [Metric("vllm:num_preemptions", self.preemptions), Metric("vllm:gpu_cache_usage_perc", 0.5)]

    def generate(self, prompts, sampling_params, use_tqdm=True):
        self.preemptions += 1
        outputs = []
        # Answers depend only on the prompt, so a resumed run must match an uninterrupted one exactly.
        if sampling_params.temperature > 0:
            self.policy_calls += 1
            for i, prompt in enumerate(prompts):
                # FAKE_BY_ROUND: the same answers for every condition, to compare their prompts.
                pick = digest(f"{self.policy_calls}-{i}" if BY_ROUND else prompt)
                answer = GOOD if pick % 3 == 0 else BAD
                steps = STEPS if pick % 2 else STEPS.replace("12", str(pick % 50))
                text = f"<answer>{steps} **Answer**: {answer}</answer>" if pick % 7 else "no tags"
                outputs.append(RequestOutput(prompt, text, "length" if i < 10 else "stop"))
            # Time grows with the prompt, as with a real model.
            time.sleep(0.01 + sum(len(p) for p in prompts) * 1e-8)
        else:
            replies = ["**Answer**: 3.", "**Answer**: 1.", "**Answer**: 0.", "**Answer**: 10.", "no score"]
            self.judge_calls += 1
            outputs = [
                RequestOutput(p, replies[digest(f"j{self.judge_calls}-{i}" if BY_ROUND else p) % len(replies)], "stop")
                for i, p in enumerate(prompts)
            ]
            time.sleep(0.01)
        time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
        return outputs


class Task:
    def get_input(self, idx):
        return f"{idx % 13 + 1} {idx // 13 % 13 + 1} 6 8"  # all different for 900-999


def module(name, **attributes):
    fake = types.ModuleType(name)
    fake.__dict__.update(attributes)
    sys.modules[name] = fake
    return fake


def install():
    module("vllm", LLM=LLM, SamplingParams=SamplingParams)
    module("transformers", AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda _: None))
    module("datasets", load_dataset=None)
    module("openai", OpenAI=None)
    module("tqdm")
    module("tot")
    module("tot.tasks", get_task=lambda _: Task())
    module("tot.prompts")
    module(
        "tot.prompts.game24",
        standard_prompt="", cot_prompt="", propose_prompt="", value_prompt="", value_last_step_prompt="",
    )
