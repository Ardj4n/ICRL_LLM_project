"""What each condition does where the patched source calls a hook (see patches.py)."""
import random
import re

# R of C7's max(0.1, 1 - m/R): the primary horizon, also in 50-round runs (PROTOCOL_GAME24.md, 2026-12-03).
PRIMARY_ROUNDS = 25
DEMO_REWARD = re.compile(r"\*\*Reward\*\*: 0 *\n")


class Hooks:
    def __init__(self, condition, seed, rounds):
        self.condition, self.seed, self.rounds = condition, seed, rounds
        self.problem_of = {}  # question -> problem index, filled when the problems are loaded
        self.log = {}         # problem -> {"mode", "memory_len"} for the current round

    def demos(self, text):
        if self.condition == "C5":
            text, n = DEMO_REWARD.subn("", text)
        elif self.condition == "W1":
            text, n = DEMO_REWARD.subn(lambda m: m.group().replace("Reward", "Regret").replace("0", "19"), text)
        else:
            n = len(DEMO_REWARD.findall(text))
        assert n == 5, f"expected 5 demo rewards, found {n}"
        return text

    def memory(self, question, attempts, round_index):
        kept = {
            "C2": lambda: attempts[-3:],
            "C3": lambda: [],
            "C4": lambda: [a for a in attempts if float(a["gpt_eval_reward_list"][3]) == 10],
            "C6": lambda: sorted(attempts, key=lambda a: float(a["gpt_eval_return"])),  # stable: ties chronological
        }.get(self.condition, lambda: attempts)()
        self.log[self.problem_of[question]] = {
            "mode": "autonomous" if self.condition in ("W2", "W3") else None, "memory_len": len(kept)}
        return kept

    def explore_probability(self, m):
        return 1.0 if m == 0 else max(0.1, 1 - m / self.rounds)

    def exploit(self, question, attempts, round_index):
        problem = self.problem_of[question]
        if self.condition == "C7":
            draw = random.Random(f"{self.seed}-{round_index}-{problem}").random()
            exploit = draw >= self.explore_probability(len(attempts))
        else:
            exploit = round_index % 2 == 1
        self.log[problem]["mode"] = "exploit" if exploit else "explore"
        return exploit

    @staticmethod
    def regret(reward, best):
        return f"{best - float(reward):.2f}"
