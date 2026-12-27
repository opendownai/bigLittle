#!/usr/bin/env python3
"""Checks for the random gate, the random pick, and the money ledger.

Run: python3 automation/test_prediction_cycle.py
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from automation import prediction_cycle as cycle  # noqa: E402
from models.ane_lottery_evaluator import (  # noqa: E402
    gate_decision,
    uniform_number_nll,
)


def losses(gap: float, spread: float = 0.1, count: int = 72) -> list[float]:
    base = uniform_number_nll() + gap
    return [base + (spread if i % 2 else -spread) for i in range(count)]


def result(issue: str, tier: str | None, **extra):
    return {
        "schemaVersion": 1,
        "issue": issue,
        "drawDate": "2026-11-30",
        "prediction": {
            "front": [3, 6, 10, 18, 26],
            "back": [1, 8],
            "method": "ane_autoregressive_masked",
        },
        "actual": {"front": [1, 6, 10, 17, 26], "back": [2, 5]},
        "frontHits": 3,
        "backHits": 0,
        "totalHits": 3,
        "condition": "3+0",
        "prizeTier": tier,
        "ruleVersion": "test",
        **extra,
    }


def official(issue: str, amount: str):
    return {
        "lotteryDrawNum": issue,
        "prizeLevelList": [
            {"prizeLevel": "七等奖(追加)", "stakeAmount": "99"},
            {"prizeLevel": "七等奖", "stakeAmount": amount},
        ],
    }


class RandomGate(unittest.TestCase):
    def test_only_clearly_better_than_random_passes(self):
        self.assertTrue(gate_decision(losses(-0.10), 0.001)["passed"])
        self.assertFalse(gate_decision(losses(-0.01), 0.001)["passed"])
        self.assertFalse(gate_decision(losses(0.0), 0.001)["passed"])
        self.assertFalse(gate_decision(losses(0.09), 0.001)["passed"])

    def test_starving_one_back_pair_is_not_skill(self):
        # 65 of 66 back pairs share all the probability. A third of the time
        # the starved pair never shows up, and every draw looks slightly good.
        gap = -math.log(66 / 65) / 7
        self.assertFalse(
            gate_decision(losses(gap, spread=0.0), 0.001)["passed"]
        )

    def test_broken_losses_are_rejected(self):
        with self.assertRaises(ValueError):
            gate_decision([float("nan")] * 72, 0.001)

    def test_gate_result_decides_the_numbers(self):
        model = {"front": [1, 2, 3, 4, 5], "back": [1, 2], "method": "m"}
        self.assertEqual(
            cycle.choose_prediction({"passed": True}, model, "sha", "27001"),
            model,
        )
        pick = cycle.choose_prediction(
            {"passed": False}, model, "sha", "27001"
        )
        self.assertEqual(pick["method"], "random_seeded")


class RandomPick(unittest.TestCase):
    def test_same_input_same_numbers_and_always_valid(self):
        seen = set()
        for number in range(3000):
            issue = f"{number:05d}"
            pick = cycle.seeded_random_pick("sha", issue)
            self.assertEqual(pick, cycle.seeded_random_pick("sha", issue))
            self.assertEqual(len(set(pick["front"])), 5)
            self.assertEqual(len(set(pick["back"])), 2)
            self.assertTrue(set(pick["front"]) <= set(range(1, 36)))
            self.assertTrue(set(pick["back"]) <= set(range(1, 13)))
            seen.update(pick["front"])
        self.assertEqual(seen, set(range(1, 36)))


class Ledger(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def write(self, value):
        cycle.atomic_write_json(
            self.directory / f"{value['issue']}_result.json", value
        )

    def summary(self):
        cycle.rebuild_performance_summary(self.directory)
        return cycle.read_json(
            self.directory / "prediction_performance.json"
        )["ledger"]

    def test_official_amount_ignores_extra_stake_and_bad_values(self):
        self.assertEqual(
            cycle.parse_official_prize(official("1", "1,007"), "七等奖"), 1007
        )
        for amount in ("", "---", "0", "None"):
            self.assertIsNone(
                cycle.parse_official_prize(official("1", amount), "七等奖")
            )

    def test_malformed_prize_rows_stay_pending(self):
        self.write(result("26137", "七等奖"))
        for levels in ([None], None, "x", [{}], {}):
            rows = {"26137": {"prizeLevelList": levels}}
            self.assertEqual(
                cycle.fill_missing_prizes(self.directory, lambda _: rows), 0
            )

    def test_prize_is_filled_once_published(self):
        self.write(result("26136", None))
        self.write(result("26137", "七等奖"))
        self.assertEqual(self.summary()["prizePendingIssues"], ["26137"])
        self.assertEqual(self.summary()["netYuan"], -4)

        def offline(_issues):
            raise OSError("offline")

        self.assertEqual(cycle.fill_missing_prizes(self.directory, offline), 0)
        early = {"26137": official("26137", "---")}
        self.assertEqual(
            cycle.fill_missing_prizes(self.directory, lambda _: early), 0
        )
        ready = {"26137": official("26137", "7")}
        self.assertEqual(
            cycle.fill_missing_prizes(self.directory, lambda _: ready), 1
        )
        total = self.summary()
        self.assertEqual(
            (total["stakeYuan"], total["prizeYuan"], total["netYuan"]),
            (4, 7, 3),
        )
        self.assertEqual(total["prizePendingIssues"], [])
        self.assertIn(
            "奖金：7 元", (self.directory / "26137_result.md").read_text()
        )
        self.assertEqual(
            cycle.fill_missing_prizes(self.directory, offline), 0
        )

    def test_methods_are_counted_separately(self):
        self.write(result("26136", "七等奖", prizeYuan=5))
        random_result = result("26150", None)
        random_result["prediction"]["method"] = "random_seeded"
        self.write(random_result)
        self.summary()
        text = (self.directory / "prediction_performance.md").read_text()
        self.assertIn("| 模型号 | 1 | 2 元 | 5 元 | +3 元 |", text)
        self.assertIn("| 随机号 | 1 | 2 元 | 0 元 | -2 元 |", text)
        self.assertIn("| 合计 | 2 | 4 元 | 5 元 | +1 元 |", text)


if __name__ == "__main__":
    unittest.main()
