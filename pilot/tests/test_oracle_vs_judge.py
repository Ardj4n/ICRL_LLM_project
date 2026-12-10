"""Hand-checked cases for oracle_vs_judge.py. Standard library only; reads no branch."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle_vs_judge import add, claims_24, empty_counts, render_failure, summary, valid_not_24  # noqa: E402

FULL = "**Response** Step1: 10 - 6 = 4 (left: 4 5 4) Step2: 5 - 4 = 1 (left: 4 1) Step3: 4 * 1 = 4 (left: 4) **Answer**: (10 - 6) * (5 - 4) * 4 = 4"
Q = "4 5 6 10"

# The authors' rendering (game24_icrl.py:175-181).
assert render_failure(FULL) is None
assert render_failure("") == "empty"
assert render_failure("**Response** Step1: 1 Step2: 2") == "partial"
assert render_failure("**Response** Step1: 1 Step2: 2 Step3: 3") == "partial"  # no **Answer**

# A valid expression whose value is not 24, and whether the answer says 24.
assert not valid_not_24(FULL, Q) and not claims_24(FULL)  # 4 is used twice
assert valid_not_24("**Answer**: (10 - 6) * 5 - 4 = 16", Q) and not claims_24("**Answer**: (10 - 6) * 5 - 4 = 16")
assert valid_not_24("**Answer**: (10 - 6) * 5 - 4 = 24.", Q) and claims_24("**Answer**: (10 - 6) * 5 - 4 = 24.")
assert not valid_not_24("**Answer**: (10 - 6) * 5 + 4 = 24", Q)  # solved
assert not valid_not_24("**Answer**: 4 * 6 = 24", Q)  # not the inputs

# Counting: one reachable step judged 0 because the reply had no score, one sure step that is right.
attempt = {"answer": FULL, "question": Q, "finish": "stop", "memory_len": 0, "solved_authors_strict": False,
           "scores": ["3.00", "0.00", "0.00", "0.00"], "total": "3.00", "judge_gave_score": [True, False, True, True]}
c = empty_counts()
assert add(c, {"judge_skipped": False}, [attempt], [{"phase": "judge", "n_prompts": 4, "finish_length": 1}])
s = summary(c)
# Step 1 left 4 5 4: 4 * 5 + 4 = 24, reachable, scored 3. Step 2 left 4 1: not reachable, 0. Step 3 left 4: not, 0.
assert c["step"]["1"]["reach_n"] == 1 and c["step"]["1"]["reach_pos"] == 1
assert c["step"]["2"]["unreach_zero"] == 1 and c["step"]["3"]["unreach_zero"] == 1
assert s["sure_correct"] == 1.0 and s["step_agreement"]["pooled"] == 1.0
assert c["missing"]["2"] == 1 and c["missing_reachable"]["2"] == 0
assert c["answer"]["0_unsolved"] == 1 and c["valid_not_24"] == 0 and s["judge_cut"] == 0.25
print("ok")
