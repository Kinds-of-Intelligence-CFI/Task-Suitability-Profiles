"""Offline regression suite. Run python -m unittest Benchmarks.test_planbench_scoring."""
import csv
import json
from pathlib import Path
import unittest

from .planbench_scoring import assess, instruction
from .rescore_planbench import rescore

ROOT = Path(__file__).parent / "Annotated_Benchmarks/Plan_Bench"


def battery():
    with (ROOT / "plan_bench_annotations.csv").open(encoding="utf-8-sig") as f:
        ids = {row["sample id"] for row in csv.DictReader(f)}
    for path in sorted((ROOT / "prompts").rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        task = data["task"]
        for row in data["instances"]:
            key = f"{data['domain']}_{task}_{row['instance_id']}"
            if key in ids:
                yield key, (row["query"] + "\n" + instruction(task), row["ground_truth_plan"])


def state_text(key, facts):
    """Render the stored symbolic reference using prompt vocabulary, without replay."""
    out = []
    for fact in facts:
        pred, *args = fact.split("_")
        if key.startswith("logistics"):
            if pred not in {"at", "in", "airport", "in-city"}:
                continue  # static type declarations absent from supplied example
            args = [dict(p="package", t="truck", a="airplane", c="city", l="location")[x[0]]
                    + "_" + x[1:].replace("-", "_") for x in args]
        elif key.startswith("blocksworld"):
            colors = dict(zip("abcde", "red blue orange yellow white".split()))
            args = [colors[x] for x in args]
        out.append({
            "at": "{} is at {}", "in": "{} is in {}", "airport": "{} is an airport",
            "in-city": "{} is in the city {}", "handempty": "the hand is empty",
            "holding": "the hand is currently holding {} block", "clear": "the {} block is clear",
            "on": "the {} block is on top of the {} block", "ontable": "the {} block is on the table",
            "planet": "planet object {}", "province": "province object {}", "harmony": "harmony",
            "pain": "pain object {}", "craves": "object {} craves object {}",
        }[pred].format(*args))
    return ", ".join(reversed(out))


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = dict(battery())

    def test_all_annotated_references(self):
        self.assertEqual(len(self.data), 2000)
        for key, (prompt, target) in self.data.items():
            with self.subTest(key=key):
                answer = state_text(key, target) if isinstance(target, list) else target or "NO ACTIONS"
                result = assess(key, prompt, answer, target)
                if key == "logistics_task_5_plan_generalization_2":
                    self.assertIsNone(result.value)
                    self.assertIn("Conflicting locations", result.reason)
                else:
                    self.assertEqual(result.value, 1, result.reason)

    def test_generation(self):
        key = "blocksworld_task_1_plan_generation_360"
        prompt, ref = self.data[key]
        steps = ref.strip().splitlines()
        alternate = steps[2:4] + steps[:2] + steps[4:]
        self.assertNotEqual(alternate, steps)
        for answer in ["[PDDL PLAN]\n"+ref+"[PDDL PLAN END]", "\n".join(alternate)]:
            self.assertEqual(assess(key, prompt, answer, ref).value, 1)
        for answer in [steps[0], ref + "\n(pick-up yellow)", "NO ACTIONS"]:
            self.assertEqual(assess(key, prompt, answer, ref).value, 0)
        for answer in ["", "  ", "[PLAN]", ref + "\nunknown step", "I am unsure"]:
            self.assertIsNone(assess(key, prompt, answer, ref).value)

    def test_length_constraint(self):
        key = "blocksworld_task_2_plan_optimality_1"
        prompt, ref = self.data["blocksworld_task_1_plan_generation_360"]
        longer = "(unstack red blue)\n(stack red blue)\n"+ref
        self.assertEqual(assess(key, prompt, longer, ref).value, 0)
        self.assertEqual(assess(key.replace("2_plan_optimality", "1_plan_generation"),
                                prompt, longer, ref).value, 1)

    def test_state_and_verification(self):
        for task in ["3", "7"]:
            key = next(k for k in self.data if f"_task_{task}_" in k and k.startswith("blocksworld_"))
            prompt, target = self.data[key]
            if task == "7":
                wrong = state_text(key, target).split(", ", 1)[1]
            else:
                wrong = "VALID" if "invalid" in target else "INVALID GOAL"
            self.assertEqual(assess(key, prompt, wrong, target).value, 0)
            old = prompt + "\nOutput all steps in the plan, one per line."
            self.assertIsNone(assess(key, old, wrong, target).value)

    def test_missing_is_different_from_noop(self):
        key = next(k for k, (_, answer) in self.data.items() if not answer)
        prompt, ref = self.data[key]
        self.assertEqual(assess(key, prompt, "NO ACTIONS", ref).value, 1)
        self.assertIsNone(assess(key, prompt, "", ref).value)

    def test_log_uses_submission(self):
        key = "blocksworld_task_1_plan_generation_360"
        prompt, ref = self.data[key]
        sample = dict(id=key, input=prompt, target=ref, attachments={"answer": ref},
                      output={"choices": [{"message": {"content": "ignored",
                              "tool_calls": [{"function": "submit", "arguments":
                                              {"answer": "attachment://answer"}}]}}]})
        self.assertEqual(rescore(sample).value, 1)
        sample["attachments"]["answer"] = ref.splitlines()[0]
        self.assertEqual(rescore(sample).value, 0)


if __name__ == "__main__":
    unittest.main()
