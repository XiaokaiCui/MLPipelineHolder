"""A nested run_block executes the target without warming up its ancestors."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlpipelineholder import PipelineHolder, ResolutionError


def seed() -> int:
    return 7


def make_windows(model: int) -> int:
    return model + 1


def prepare(seed: int) -> int:
    return seed * 2


def make_result(prepared: int) -> int:
    return prepared + 1


def finalize(result: int) -> int:
    return result + 1


class NestedRunBlockTests(unittest.TestCase):
    def test_cached_earlier_branch_is_not_retrained(self) -> None:
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            root = PipelineHolder("root", {}, project / "root")
            h7 = PipelineHolder("h7_forecast", {}, project / "h7")
            train = h7.add_block("train_model", 1)
            train.register_function(seed, ["model"])
            h90 = PipelineHolder("h90_forecast", {}, project / "h90")
            target = h90.add_block("window_datasets", 1)
            target.register_function(make_windows, ["windows"])
            root.add_child_pipeline(h7, 7)
            root.add_child_pipeline(h90, 90)
            root.run_all()
            root_runs, h7_runs = len(root.run_history), len(h7.run_history)

            with (
                patch.object(train, "execute", wraps=train.execute) as retrain,
                patch.object(target, "execute", wraps=target.execute) as target_run,
            ):
                record = root.run_block(
                    "h90_forecast", "window_datasets", overrides={"model": 20}
                )

            retrain.assert_not_called()
            target_run.assert_called_once()
            self.assertEqual(record.executed_blocks, ["window_datasets"])
            self.assertEqual(len(root.run_history), root_runs)
            self.assertEqual(len(h7.run_history), h7_runs)
            self.assertEqual(h7.get_value("model"), 7)
            self.assertEqual(root.get_value("windows"), 21)

    def test_missing_upstream_is_not_run_and_can_be_overridden(self) -> None:
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            root = PipelineHolder("root", {}, project / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(seed, ["model"])
            child = PipelineHolder("h90_forecast", {}, project / "h90")
            target = child.add_block("window_datasets", 1)
            target.register_function(make_windows, ["windows"])
            root.add_child_pipeline(child, 2)

            with patch.object(setup, "execute", wraps=setup.execute) as upstream:
                with self.assertRaisesRegex(ResolutionError, "Cannot resolve argument 'model'"):
                    root.run_block("h90_forecast", "window_datasets")
                record = root.run_block(
                    "h90_forecast", "window_datasets", overrides={"model": 10}
                )

            upstream.assert_not_called()
            self.assertEqual(record.executed_blocks, ["window_datasets"])
            self.assertFalse(root.has_visible_output("model"))
            self.assertEqual(root.get_value("windows"), 11)
            self.assertEqual(root.run_history, [])

    def test_deep_target_syncs_ancestors_without_running_their_stages(self) -> None:
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            root = PipelineHolder("root", {}, project / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(seed, ["seed"])
            middle = PipelineHolder("middle", {}, project / "middle")
            prep = middle.add_block("prepare", 1)
            prep.register_function(prepare, ["prepared"])
            inner = PipelineHolder("inner", {}, project / "inner")
            target = inner.add_block("target", 1)
            target.register_function(make_result, ["result"])
            middle.add_child_pipeline(inner, 2)
            root.add_child_pipeline(middle, 2)
            root.add_block("final", 3).register_function(finalize, ["final_result"])
            root.run_all()
            self.assertEqual(root.get_value("final_result"), 16)
            root_runs, middle_runs = len(root.run_history), len(middle.run_history)
            inner_runs = len(inner.run_history)

            with (
                patch.object(setup, "execute", wraps=setup.execute) as root_upstream,
                patch.object(prep, "execute", wraps=prep.execute) as middle_upstream,
                patch.object(target, "execute", wraps=target.execute) as target_run,
            ):
                record = root.run_block(
                    "middle", "inner", "target", overrides={"prepared": 20}
                )

            root_upstream.assert_not_called()
            middle_upstream.assert_not_called()
            target_run.assert_called_once()
            self.assertEqual(record.executed_blocks, ["target"])
            self.assertEqual(len(root.run_history), root_runs)
            self.assertEqual(len(middle.run_history), middle_runs)
            self.assertEqual(len(inner.run_history), inner_runs + 1)
            self.assertEqual(middle.get_value("prepared"), 14)
            self.assertEqual(root.get_value("seed"), 7)
            self.assertEqual(root.get_value("result"), 21)
            self.assertFalse(root.has_visible_output("final_result"))


if __name__ == "__main__":
    unittest.main()
