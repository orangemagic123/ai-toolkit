"""Regression tests for training timers. No model or device is required."""

import unittest
from unittest.mock import patch

from toolkit.timer import Timer


class TimerTests(unittest.TestCase):
    def test_decoder_loss_inside_training_step(self):
        timer = Timer()
        with patch("toolkit.timer.time.time", side_effect=[0, 1, 2, 4, 7, 10]):
            timer.start("train_loop")
            with timer("calculate_loss"):
                with timer("decoder_loss"):
                    pass
                self.assertEqual(timer.current_timer, "calculate_loss")
            timer.stop("train_loop")

        self.assertEqual(list(timer.timers["decoder_loss"]), [2])
        self.assertEqual(list(timer.timers["calculate_loss"]), [6])
        self.assertEqual(list(timer.timers["train_loop"]), [10])
        self.assertIsNone(timer.current_timer)
        self.assertFalse(timer.active_timers)

    def test_repeated_name_preserves_each_start(self):
        timer = Timer()
        with patch("toolkit.timer.time.time", side_effect=[0, 1, 2, 3, 5, 8]):
            timer.start("step")
            with timer("step"):
                with timer("step"):
                    pass
            timer.stop("step")
        self.assertEqual(list(timer.timers["step"]), [1, 4, 8])
        self.assertFalse(timer.active_timers)

    def test_caught_inner_error_preserves_parent_and_print_hook(self):
        timer = Timer()
        reports = []
        timer.add_after_print_hook(reports.append)
        with patch("toolkit.timer.time.time", side_effect=[0, 1, 4]):
            with timer("outer"):
                with self.assertRaisesRegex(RuntimeError, "failure"):
                    with timer("inner"):
                        raise RuntimeError("failure")
                self.assertEqual(timer.current_timer, "outer")
                self.assertEqual(timer.active_timers, {"outer": 0})
        with patch("toolkit.timer.is_ui", True):
            timer.print()
        self.assertEqual(reports, [{"outer": 4}])

    def test_uncaught_error_cancels_both_and_allows_retry(self):
        timer = Timer()
        with self.assertRaisesRegex(ValueError, "loss failure"):
            with timer("calculate_loss"):
                with timer("decoder_loss"):
                    raise ValueError("loss failure")
        self.assertFalse(timer.active_timers)
        self.assertIsNone(timer.current_timer)
        with timer("calculate_loss"):
            with timer("decoder_loss"):
                pass
        self.assertEqual(len(timer.timers["calculate_loss"]), 1)
        self.assertEqual(len(timer.timers["decoder_loss"]), 1)

    def test_manual_api_buffer_and_reset(self):
        timer = Timer(max_buffer=2)
        timer.start("cancelled")
        timer.cancel("cancelled")
        with self.assertRaisesRegex(ValueError, "was not started"):
            timer.stop("cancelled")
        with patch("toolkit.timer.time.time", side_effect=[0, 1, 2, 4, 5, 8]):
            for _ in range(3):
                timer.start("step")
                timer.stop("step")
        self.assertEqual(list(timer.timers["step"]), [2, 3])
        with timer("outer"):
            with timer("outer"):
                timer.reset()
        self.assertIsNone(timer.current_timer)
        self.assertFalse(timer.timers)
        self.assertFalse(timer.active_timers)


if __name__ == "__main__":
    unittest.main()
