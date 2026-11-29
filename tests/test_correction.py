"""Offline regression tests for the extracted signed recentering path."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mcr_rase import PanelController, fit_bias_shifts
from mcr_rase.correction import apply_signed_reliability
from mcr_rase.schema import MCR_AGENT_NAMES


class SignedRecenteringTests(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.path = Path(sandbox.name) / "calibration.jsonl"
        self.agent = MCR_AGENT_NAMES[0]

    def record(self, strength, *, label=0, status="valid", abstain=False):
        return {
            "ground_truth": label,
            "all_agent_outputs": {
                self.agent: {
                    "status": status,
                    "strength": strength,
                    "confidence": 0.0 if abstain else 0.8,
                    "abstain": abstain,
                }
            },
        }

    def save(self, records):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    def test_normal_fitting_returns_a_shift_for_each_expert(self):
        outputs = {
            agent: {"status": "valid", "strength": 0.25 if j % 2 == 0 else 0.75}
            for j, agent in enumerate(MCR_AGENT_NAMES)
        }
        self.save([{"all_agent_outputs": outputs}])
        self.assertEqual(
            fit_bias_shifts(self.path),
            {agent: 0.5 - record["strength"] for agent, record in outputs.items()},
        )

    def test_median_based_shift(self):
        self.save([self.record(x) for x in (0.125, 0.25, 1.0, 0.375)])
        self.assertEqual(fit_bias_shifts(self.path), {self.agent: 0.1875})

    def test_abstention_filtering(self):
        self.save([self.record(0.75), self.record(0.0, abstain=True)])
        self.assertEqual(fit_bias_shifts(self.path), {self.agent: -0.25})

    def test_invalid_response_filtering(self):
        self.save([self.record(0.75), self.record(0.0, status="invalid"),
                   self.record(False), self.record("0.0")])
        self.assertEqual(fit_bias_shifts(self.path), {self.agent: -0.25})

    def test_empty_calibration_input(self):
        self.save([])
        with self.assertRaisesRegex(ValueError, "contains no records"):
            fit_bias_shifts(self.path)
        self.save([self.record(0.0, abstain=True)])
        with self.assertRaisesRegex(ValueError, "no usable agent strengths"):
            fit_bias_shifts(self.path)

    def test_maximum_shift_clipping(self):
        self.save([self.record(0.0)])
        self.assertEqual(fit_bias_shifts(self.path, base_rate=0.9), {self.agent: 0.75})
        self.save([self.record(1.0)])
        self.assertEqual(fit_bias_shifts(self.path, base_rate=0.1), {self.agent: -0.75})

    def test_threshold_equality_is_positive_after_correction(self):
        self.save([self.record(0.25)])
        shifts = fit_bias_shifts(self.path)
        records = self.record(0.25)["all_agent_outputs"]
        result, _, _, _ = PanelController(offsets=shifts).fuse([self.agent], {self.agent: 1.0}, records)
        self.assertEqual(result["confidence"], 0.5)
        self.assertEqual(result["predicted_label"], 1)

    def test_label_independence(self):
        strengths = (0.125, 0.25, 1.0)
        self.save([self.record(s, label=0) for s in strengths])
        first = fit_bias_shifts(self.path)
        self.save([self.record(s, label=1) for s in strengths])
        self.assertEqual(fit_bias_shifts(self.path), first)

    def test_input_immutability(self):
        records = self.record(0.75)["all_agent_outputs"]
        original = deepcopy(records)
        self.save([{"all_agent_outputs": records}])
        before = self.path.read_bytes()
        shifts = fit_bias_shifts(self.path)
        changed = apply_signed_reliability(records, shifts)
        self.assertEqual(changed[self.agent]["strength"], 0.5)
        self.assertEqual(records, original)
        self.assertEqual(self.path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
