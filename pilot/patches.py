"""Edit the authors' source in memory, so that authors/ stays as published.

Each patch is (text to find, replacement) and must match exactly once: if the authors' file
changes, the run stops instead of silently running something else. HOOKS, PROBLEM_OFFSETS,
START_ROUND and RESTORE_MEMORY are set in the module before it runs
(see run_game24_pilot.import_authors_module). What the conditions mean: PROTOCOL_GAME24.md.
"""
import hashlib

# The one code path that every condition runs. For C1 the hooks do what the authors' code does.
BASE = [
    ("    for idx in range(num_samples):\n        question = task.get_input(900+idx)",
     "    for idx in PROBLEM_OFFSETS:\n        question = task.get_input(900+idx)"),
    ("    num_samples = len(samples)\n",
     "    num_samples = len(samples)\n    RESTORE_MEMORY(samples)\n"),
    ("    for round_idx in range(n):\n",
     "    for round_idx in range(START_ROUND, n):\n"),
    ("one_shot_prompt = f.read()",
     "one_shot_prompt = HOOKS.demos(f.read())"),
    ('for weak_demo in sample["weak_demos"][-num_weak_demo:]:',
     'for weak_demo in HOOKS.memory(sample["question"], sample["weak_demos"], round_idx):'),
    ("if round_idx % 2 == 1:",
     'if HOOKS.exploit(sample["question"], sample["weak_demos"], round_idx):'),
]

TAGS = [f"<Reward: {{weak_demo['gpt_eval_reward_list'][{i}]}}>" for i in range(3)]
TOTAL = '''prompt += f"""**Reward**: {weak_demo['gpt_eval_return']}. \\n"""\n                            \n'''

AUTONOMOUS = [("\nICRL = 1\n", "\nICRL = 0\n"),
              ("\nexploration_or_exploitation = 0\n", "\nexploration_or_exploitation = 1\n")]

CONDITIONS = {
    # These differ from C1 in a hook only (conditions.py).
    "C1": [], "C2": [], "C3": [], "C4": [], "C6": [], "C7": [],
    "C8": [],  # the judge's replies come from the oracle (run_game24_pilot.py, ORACLE below); the source is C1's
    "C5": [(f'f"{tag} Step"', 'f"Step"') for tag in TAGS[:2]]
    + [(f'f"{TAGS[2]} **Answer**"', 'f"**Answer**"'),
       (TOTAL, 'prompt += "\\n"\n                            \n')],
    "W1": [(tag, f"<Regret: {{HOOKS.regret(weak_demo['gpt_eval_reward_list'][{i}], 3)}}>") for i, tag in enumerate(TAGS)]
    + [(TOTAL, TOTAL.replace("**Reward**", "**Regret**").replace(
        "{weak_demo['gpt_eval_return']}", "{HOOKS.regret(weak_demo['gpt_eval_return'], 19)}")),
       ("the Reward for each step of the Response, and a total Return of the steps.",
        "the Regret for each step of the Response, and a total Regret of the steps."),
       ("and the Rewards for each step of the Response. Your task:",
        "and the Regrets for each step of the Response. Your task:"),
       ("produce a response that can achieve higher rewards, and put it in `<answer>**Response** Step1: ... Step2: ... "
        "Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format.\"\n",
        "produce a response that can achieve lower regret, and put it in `<answer>**Response** Step1: ... Step2: ... "
        "Step3: ... **Answer**: <math operations of the 4 input numbers = 24></answer>` format.\"\n")],
    "W2": AUTONOMOUS,
    "W3": AUTONOMOUS + [
        ("You have two options, exploration or exploitation. For exploration, provide",
         "You have two options, Option A or Option B. For Option A, provide"),
        ("For exploitation, based on", "For Option B, based on")],
}
# Not used by these: the judge's scores never reach the policy.
NO_JUDGE = {"C3", "C5"}
# No LLM judge: the exact oracle (oracle.py) answers the authors' judge prompts (PROTOCOL_GAME24.md, 2026-12-10).
ORACLE = {"C8"}


def patched_source(source, condition):
    for old, new in BASE + CONDITIONS[condition]:
        if source.count(old) != 1:
            raise SystemExit(f"{condition}: patch target found {source.count(old)} times, expected 1: {old[:80]!r}")
        source = source.replace(old, new)
    return source, hashlib.sha256(source.encode()).hexdigest()
