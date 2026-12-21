"""Fast checks for the offline long-context timing reports."""

import unittest

from long_benchmark import paired_trials, pipeline_chunks, weight_passes


class PipelineReport(unittest.TestCase):
    def test_continuous_prompt(self):
        log = "pipeline 5 5 2.0 1.0\npipeline 11 6 3.0 2.0\n"
        self.assertEqual(list(pipeline_chunks(log))[-1], [11, 6, "3.0", "2.0", 2.2, 3.67])
        with self.assertRaises(ValueError):
            list(pipeline_chunks(log.replace("11 6", "12 6")))

    def test_traffic_pairs(self):
        log = "cpu_weights 80 optimized 70\ncpu_weights 80 original 100\n"
        self.assertEqual(list(weight_passes(log, [[80, 80]])), [[80, 80, 100, 70, 30]])
        with self.assertRaises(ValueError):
            list(weight_passes(log, [[80, 80], [112, 32]]))

    def test_comparison_order_and_lengths(self):
        def record(label):
            return f"paired 30 {label} 96 steps 5.0s CPU 2.0s\n"

        old, l1, new = map(record, ["previous", "l1", "current"])
        normal = old + new + new + old
        pipeline = old + l1 + new + new + l1 + old
        self.assertEqual(len(paired_trials(normal, [30], False)), 4)
        self.assertEqual(len(paired_trials(pipeline, [30], True)), 6)
        for log in [normal, pipeline + old, pipeline.replace("96", "10", 1)]:
            with self.assertRaises(ValueError):
                paired_trials(log, [30], True)


if __name__ == "__main__":
    unittest.main()
