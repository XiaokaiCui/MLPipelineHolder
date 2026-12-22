from __future__ import annotations

import errno
import pickle
import random
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

from mlpipelineholder import PersistenceError, PipelineHolder, RegistrationError
from mlpipelineholder.core.models import ArtifactRecord, RuntimeValueReference


def _baseline_file(base: Path, entry: dict[str, Any]) -> Path:
    generation = entry.get("generation")
    if isinstance(generation, str):
        base = base / "generations" / generation
    return base / entry["file"]


def draw(scale: int, items: list[int]) -> tuple[float, int, int]:
    items.append(10)
    return random.random(), int(np.random.randint(100_000)), scale + len(items)


def read_items(items: list[int]) -> int:
    return len(items)


def mutate_items(items: list[int]) -> int:
    items.append(2)
    return len(items)


def mutate_items_then_fail(items: list[int]) -> int:
    items.append(2)
    raise RuntimeError("boom after mutation")


def consume_with_missing(items: list[int], missing: int) -> int:
    return len(items) + missing


def always_true() -> bool:
    return True


def optional_draw() -> float:
    return random.random()


def produce_scoped_x() -> int:
    return 3


def consume_scoped_x(x: int) -> int:
    return x + 1


class CleanStartSeedTests(unittest.TestCase):
    def test_seeded_clean_run_restores_config_and_constant_values(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {"scale": 2}, Path(tmp) / "root")
            pipeline.set_constant_value("items", [1])
            pipeline.add_block("drawing", 1).register_function(draw, ["py", "np", "score"])
            pipeline.set_seed(123)
            pipeline.run_all()
            expected = tuple(pipeline.get_value(name) for name in ("py", "np", "score"))
            self.assertEqual(expected[-1], 4)
            pipeline.set_config("scale", 10)
            pipeline.set_constant_value("items", [9, 9])
            pipeline.set_constant_value("late", 3)
            pipeline.run_all(clean_start=True)
            self.assertEqual(tuple(pipeline.get_value(name) for name in ("py", "np", "score")), expected)
            self.assertEqual(pipeline.get_config_value("scale"), 2)
            self.assertEqual(pipeline.manual_values["items"], [1])
            self.assertNotIn("late", pipeline.manual_values)
            pipeline.run_all(clean_start=True)
            self.assertEqual(tuple(pipeline.get_value(name) for name in ("py", "np", "score")), expected)
            self.assertEqual(pipeline.manual_values["items"], [1])
            self.assertGreaterEqual(len(pipeline.run_history), 3)

    def test_first_child_execution_snapshots_sibling_and_child_clean_scope(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"parent_config": 1}, Path(tmp) / "root")
            left = PipelineHolder("left", {"own": 1}, Path(tmp) / "left")
            right = PipelineHolder("right", {"own": 2}, Path(tmp) / "right")
            left.set_constant_value("items", [1])
            right.set_constant_value("items", [1, 2])
            left.add_block("count", 1).register_function(read_items, ["left_count"])
            right.add_block("count", 1).register_function(read_items, ["right_count"])
            root.add_child_pipeline(left, 1)
            root.add_child_pipeline(right, 2)
            root.set_seed(5)
            root.run_block("left")
            right.set_constant_value("items", [9])
            right.set_constant_value("late", 3)
            root.set_constant_value("root_late", 5)
            left.set_config("own", 7)
            root.set_config("parent_config", 8)
            left.run_all(clean_start=True)
            self.assertEqual(left.get_config_value("own"), 1)
            self.assertEqual(root.get_config_value("parent_config"), 8)
            self.assertEqual(right.manual_values["items"], [9])
            root.run_all(clean_start=True)
            self.assertEqual(root.get_config_value("parent_config"), 1)
            self.assertEqual(right.manual_values["items"], [1, 2])
            self.assertNotIn("late", right.manual_values)
            self.assertNotIn("root_late", root.manual_values)

    def test_manual_root_snapshot_replaces_all_constant_baselines(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.add_child_pipeline(child, 1)
            root.set_constant_value("item", [1])
            child.set_constant_value("child_item", [2])
            root.snapshot_constants()
            root.set_constant_value("item", [3])
            child.set_constant_value("child_item", [4])
            root.snapshot_constants()
            root.set_constant_value("item", [5])
            child.set_constant_value("later", [6])
            root.run_all(clean_start=True)
            self.assertEqual(root.manual_values["item"], [3])
            self.assertEqual(child.manual_values["child_item"], [4])
            self.assertNotIn("later", child.manual_values)
            with self.assertRaises(RegistrationError):
                child.snapshot_constants()

    def test_unrestorable_constant_does_not_block_ordinary_runs(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("bad", Lock(), copy=False)
            root.add_block("draw", 1).register_function(optional_draw, ["result"])
            root.run_all()
            self.assertIsNotNone(root.get_value("result"))
            self.assertIsNotNone(root._clean_baseline_error)
            with self.assertRaisesRegex(RegistrationError, "Clean baseline unavailable"):
                root.run_all(clean_start=True)
            root.set_constant_value("bad", [1])
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("bad"), [1])

    def test_clean_start_rejects_invalidation_forbidden_before_mutation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("draw", 1).register_function(optional_draw, ["value"])
            root.run_all()
            before = root.get_value("value")
            root.forbid_invalidate_objects()
            with self.assertRaisesRegex(RegistrationError, "invalidation is forbidden"):
                root.run_all(clean_start=True)
            self.assertEqual(root.get_value("value"), before)

    def test_clean_start_bypasses_precleanup_gate_and_seeded_parallel_warns(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"gate": True}, Path(tmp) / "root")
            root.add_block("first", 1).register_function(optional_draw, ["left"])
            root.add_block("second", 2).register_function(always_true, ["right"])
            root.set_gate_block("gate", True)
            root.set_seed(4)
            root.run_all()
            root.set_config("gate", False)
            root.gate_cleanup_confirmation = True
            with patch("builtins.input", side_effect=AssertionError("prompted")):
                root.run_all(clean_start=True)
            self.assertEqual(root.get_config_value("gate"), True)

    def test_save_load_preserves_seed_and_snapshots(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"scale": 2}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            root.add_block("drawing", 1).register_function(draw, ["py", "np", "score"])
            root.set_seed(42)
            root.run_all()
            expected = root.get_value("np")
            root.set_config("scale", 9)
            root.set_constant_value("items", [8])
            root.save_pipeline(Path(tmp) / "bundle")
            loaded = PipelineHolder.load_pipeline(Path(tmp) / "bundle", forced_deleting=True, trust_project=True)
            self.assertEqual(loaded._seed, 42)
            loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_value("np"), expected)
            self.assertEqual(loaded.get_config_value("scale"), 2)
            self.assertEqual(loaded.manual_values["items"], [1])


class CleanStartScopeTests(unittest.TestCase):
    def test_sibling_only_output_name_allows_capture_and_clean_start(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            sibling_a = PipelineHolder("a", {}, Path(tmp) / "a")
            sibling_a.add_block("produce", 1).register_function(
                produce_scoped_x, ["x"]
            )
            sibling_b = PipelineHolder("b", {}, Path(tmp) / "b")
            sibling_b.set_constant_value("x", 5)
            sibling_b.add_block("consume", 1).register_function(
                consume_scoped_x, ["y"], param_mapping={"x": "x"}
            )
            root.add_child_pipeline(sibling_a, 1)
            root.add_child_pipeline(sibling_b, 2)

            root.run_all()
            self.assertIsNotNone(root._clean_constant_baseline)
            self.assertIsNotNone(sibling_b._clean_constant_baseline)
            self.assertEqual(sibling_b.get_constant_value("x"), 5)
            self.assertEqual(root.get_value("y"), 6)

            sibling_b.set_constant_value("x", 9)
            root.run_all(clean_start=True)
            self.assertEqual(sibling_b.get_constant_value("x"), 5)
            self.assertEqual(root.get_value("y"), 6)
            sibling_b.run_all(clean_start=True)
            self.assertEqual(sibling_b.get_constant_value("x"), 5)
            self.assertEqual(sibling_b.get_value("y"), 6)

    def test_reverse_registration_order_uses_the_same_scope_rules(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            sibling_a = PipelineHolder("a", {}, Path(tmp) / "a")
            sibling_a.add_block("produce", 1).register_function(
                produce_scoped_x, ["x"]
            )
            sibling_b = PipelineHolder("b", {}, Path(tmp) / "b")
            sibling_b.add_block("consume", 1).register_function(
                consume_scoped_x, ["y"], param_mapping={"x": "x"}
            )
            root.add_child_pipeline(sibling_a, 1)
            root.add_child_pipeline(sibling_b, 2)
            sibling_b.set_constant_value("x", 5)

            root.run_all()
            self.assertEqual(sibling_b.get_constant_value("x"), 5)
            sibling_b.set_constant_value("x", 9)
            root.run_all(clean_start=True)
            self.assertEqual(sibling_b.get_constant_value("x"), 5)

    def test_constant_conflicting_with_own_scope_output_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.add_block("produce", 1).register_function(produce_scoped_x, ["x"])
            root.add_child_pipeline(child, 1)

            with self.assertRaisesRegex(RegistrationError, "declared output"):
                child.set_constant_value("x", 5)

            child.manual_values["x"] = 5
            child.para_value_dict["x"] = 5
            with self.assertRaisesRegex(
                RegistrationError, "conflicts with current registration"
            ):
                root.snapshot_constants()

    def test_constant_conflicting_with_ancestor_definition_config_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"shared": 1}, Path(tmp) / "root")
            root.config.pop("shared")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("shared", 3)
            root.add_child_pipeline(child, 1)

            with self.assertRaisesRegex(
                RegistrationError, "conflicts with current registration"
            ):
                root.snapshot_constants()
            with self.assertRaisesRegex(
                RegistrationError, "conflicts with current registration"
            ):
                root.run_all(clean_start=True)


class ConfigSnapshotTests(unittest.TestCase):
    def test_root_snapshot_replaces_configs_from_root_to_leaves(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_value": 1}, Path(tmp) / "root")
            child = PipelineHolder("child", {"child_value": 2}, Path(tmp) / "child")
            grandchild = PipelineHolder(
                "grandchild", {"leaf_value": 3}, Path(tmp) / "grandchild"
            )
            child.add_child_pipeline(grandchild, 1)
            root.add_child_pipeline(child, 1)
            root.run_all()

            root.set_config("root_value", 9)
            child.set_config("child_value", 8)
            grandchild.set_config("leaf_value", 7)
            root.snapshot_config()

            root.set_config("root_value", 5)
            child.set_config("child_value", 6)
            grandchild.set_config("leaf_value", 4)
            root.run_all(clean_start=True)

            self.assertEqual(root.get_config_value("root_value"), 9)
            self.assertEqual(child.get_config_value("child_value"), 8)
            self.assertEqual(grandchild.get_config_value("leaf_value"), 7)

    def test_child_snapshot_config_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {"value": 1}, Path(tmp) / "child")
            root.add_child_pipeline(child, 1)

            with self.assertRaisesRegex(RegistrationError, "root pipeline"):
                child.snapshot_config()
            with self.assertRaisesRegex(RegistrationError, "root pipeline"):
                child.snapshot_configs()

    def test_saved_config_snapshot_survives_round_trip(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_value": 1}, Path(tmp) / "root")
            child = PipelineHolder("child", {"child_value": 2}, Path(tmp) / "child")
            root.add_child_pipeline(child, 1)
            root.run_all()
            root.set_config("root_value", 9)
            child.set_config("child_value", 8)
            root.snapshot_configs()
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            loaded.set_config("root_value", 5)
            loaded.get_child_pipeline("child").set_config("child_value", 6)
            loaded.run_all(clean_start=True)

            self.assertEqual(loaded.get_config_value("root_value"), 9)
            self.assertEqual(
                loaded.get_child_pipeline("child").get_config_value("child_value"), 8
            )


class CleanStartCaptureScopeTests(unittest.TestCase):
    def test_child_clean_start_ignores_unrelated_root_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_cfg": 1}, Path(tmp) / "root")
            root.set_constant_value("bad", Lock(), copy=False)
            child = PipelineHolder("child", {"child_cfg": 2}, Path(tmp) / "child")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(child, 1)

            child.run_all(clean_start=True)

            self.assertEqual(child.get_value("count"), 1)
            self.assertEqual(child.get_constant_value("items"), [1])
            self.assertIsNotNone(child._clean_constant_baseline)
            self.assertIsNone(root._clean_constant_baseline)
            self.assertIsNone(root._clean_baseline_error)

    def test_child_clean_start_leaves_root_siblings_and_errors_untouched(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_cfg": 1}, Path(tmp) / "root")
            root.set_constant_value("root_value", "keep")
            sibling = PipelineHolder("sibling", {"sib_cfg": 3}, Path(tmp) / "sibling")
            sibling.set_constant_value("sibling_value", "keep")
            child = PipelineHolder("child", {"child_cfg": 2}, Path(tmp) / "child")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(sibling, 1)
            root.add_child_pipeline(child, 2)
            root.run_all()
            sibling._clean_baseline_error = "pre-existing sibling failure"
            root.set_config("root_cfg", 8)
            sibling.set_config("sib_cfg", 7)
            child.set_constant_value("items", [9])
            sibling.set_constant_value("sibling_value", "changed")

            child.run_all(clean_start=True)

            self.assertEqual(child.get_constant_value("items"), [1])
            self.assertEqual(root.get_config_value("root_cfg"), 8)
            self.assertEqual(sibling.get_config_value("sib_cfg"), 7)
            self.assertEqual(sibling.get_constant_value("sibling_value"), "changed")
            self.assertIsNotNone(root._clean_constant_baseline)
            self.assertEqual(sibling._clean_baseline_error, "pre-existing sibling failure")

    def test_child_unpicklable_constant_fails_before_mutation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_cfg": 1}, Path(tmp) / "root")
            child = PipelineHolder("child", {"child_cfg": 2}, Path(tmp) / "child")
            bad = Lock()
            child.set_constant_value("bad", bad, copy=False)
            child.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(child, 1)
            child.set_config("child_cfg", 9)

            with self.assertRaisesRegex(RegistrationError, "cannot be independently snapshotted"):
                child.run_all(clean_start=True)

            self.assertIs(child.get_constant_value("bad"), bad)
            self.assertEqual(child.get_config_value("child_cfg"), 9)
            self.assertIsNone(child._clean_constant_baseline)
            self.assertIsNotNone(child._clean_baseline_error)

    def test_failed_root_automatic_capture_does_not_poison_child_clean_start(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"root_cfg": 1}, Path(tmp) / "root")
            root.set_constant_value("bad", Lock(), copy=False)
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(child, 1)

            root.run_all()
            self.assertIsNotNone(root._clean_baseline_error)

            child.run_all(clean_start=True)
            self.assertEqual(child.get_value("count"), 1)
            self.assertIsNotNone(root._clean_baseline_error)
            self.assertIsNotNone(child._clean_constant_baseline)

    def test_root_snapshot_still_reports_genuine_failures(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("bad", Lock(), copy=False)
            root.add_child_pipeline(child, 1)

            with self.assertRaisesRegex(RegistrationError, "cannot be independently snapshotted"):
                root.snapshot_constants()
            child.set_constant_value("bad", [1])
            root.snapshot_constants()
            self.assertIsNotNone(root._clean_constant_baseline)
            self.assertIsNotNone(child._clean_constant_baseline)
            self.assertEqual(child.get_constant_value("bad"), [1])


def reseed_user() -> float:
    random.seed(999)
    np.random.seed(999)
    return random.random()


class CleanStartAdditionalTests(unittest.TestCase):
    def test_custom_reseed_controls_downstream_without_per_node_reset(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("user", 1).register_function(reseed_user, ["user_draw"])
            root.add_block("later", 2).register_function(optional_draw, ["later_draw"])
            root.set_seed(20)
            root.run_all(clean_start=True)
            first = root.get_value("later_draw")
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("later_draw"), first)
            independent = random.Random(999)
            independent.random()
            self.assertEqual(first, independent.random())

    def test_manual_snapshot_failure_keeps_previous_baseline(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("kept", [1])
            root.snapshot_constants()
            before = dict(root._clean_constant_baseline or {})
            root.manual_values["legacy_bad"] = Lock()
            with self.assertRaisesRegex(RegistrationError, "cannot be independently snapshotted"):
                root.snapshot_constants()
            self.assertEqual(root._clean_constant_baseline, before)
            root.run_all(clean_start=True)
            self.assertEqual(root.manual_values, {"kept": [1]})

    def test_parallel_warning_when_seed_or_second_function_added(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            first = root.add_block("parallel", 1)
            first.register_function(optional_draw, ["left"])
            root.set_seed(12)
            with patch.object(root.logger, "warning") as log:
                first.register_function(always_true, ["right"])
            self.assertTrue(any("parallel" in str(call) and "not be reproducible" in str(call)
                                for call in log.call_args_list))
            with patch.object(root.logger, "warning") as log:
                root.set_seed(12)
            self.assertTrue(any("parallel" in str(call) for call in log.call_args_list))
            root.set_seed(None)
            with patch.object(root.logger, "warning") as log:
                root.run_all(clean_start=False)
            self.assertFalse(any("reproducible" in str(call) for call in log.call_args_list))

    def test_clean_gate_skip_does_not_prompt_with_disk_constant(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"gate": False}, Path(tmp) / "root")
            root.set_constant_value("items", [1], to_disk=True)
            root.add_block("draw", 1).register_function(optional_draw, ["value"])
            root.set_gate_block("gate", True)
            root.set_config("gate", True)
            root.run_all()
            root.gate_cleanup_confirmation = True
            with patch("builtins.input", side_effect=AssertionError("prompted")):
                record = root.run_all(clean_start=True)
            self.assertEqual(record.status, "skipped")
            self.assertEqual(root.get_constant_value("items"), [1])
            self.assertIsNone(root._gate_cleanup_predecided)


def torch_draw() -> float:
    import torch
    return float(torch.rand(()))


class CleanStartOptionalLibraryTests(unittest.TestCase):
    def test_pandas_sampling_uses_seeded_numpy_global_rng(self) -> None:
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not installed")
        def sample() -> list[int]:
            return list(pd.DataFrame({"item": list(range(100))}).sample(n=8).index)
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("sample", 1).register_function(sample, ["sampled"])
            root.set_seed(12)
            root.run_all(clean_start=True)
            first = root.get_value("sampled")
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("sampled"), first)

    def test_torch_global_seed_and_optional_deterministic_flags(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("torch", 1).register_function(torch_draw, ["draw"])
            prior_mode = torch.are_deterministic_algorithms_enabled()
            prior_benchmark = torch.backends.cudnn.benchmark
            root.set_seed(25, deterministic_torch=True)
            root.run_all(clean_start=True)
            first = root.get_value("draw")
            self.assertEqual(torch.are_deterministic_algorithms_enabled(), prior_mode)
            self.assertEqual(torch.backends.cudnn.benchmark, prior_benchmark)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("draw"), first)


class CleanStartLifecycleTests(unittest.TestCase):
    def test_late_attached_child_gets_its_own_initial_snapshot(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("first", 1).register_function(optional_draw, ["first_output"])
            root.run_all()
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("items", [3])
            child.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(child, 2)
            root.run_all()
            child.set_constant_value("items", [4, 5])
            root.run_all(clean_start=True)
            self.assertEqual(child.manual_values["items"], [3])
            self.assertEqual(child.get_value("count"), 1)

    def test_each_partial_run_can_trigger_tree_baseline(self) -> None:
        for method in ("run_block", "run_from", "run_until"):
            with self.subTest(method=method), TemporaryDirectory() as tmp:
                root = PipelineHolder("root", {}, Path(tmp) / "root")
                root.set_constant_value("items", [1])
                root.add_block("count", 1).register_function(read_items, ["count"])
                getattr(root, method)("count")
                root.set_constant_value("items", [4, 5])
                root.run_all(clean_start=True)
                self.assertEqual(root.manual_values["items"], [1])
                self.assertEqual(root.get_value("count"), 1)

    def test_seed_is_root_only_and_disabled_by_default(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.add_child_pipeline(child, 1)
            self.assertIsNone(root._seed)
            with self.assertRaises(RegistrationError):
                child.set_seed(1)
            with self.assertRaises(ValueError):
                root.set_seed(-1)
            with self.assertRaises(ValueError):
                root.set_seed(True)
            root.set_seed(0)
            root.set_seed(None)
            self.assertIsNone(root._seed)

    def test_inspection_cache_is_cleared_but_storage_and_history_remain(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            hash_id = root.save_to_storage("outside", {"stored": True})
            root.add_block("count", 1).register_function(read_items, ["count"])
            root.run_all()
            root.copy_for_inspection(["items"])
            self.assertTrue(root._inspection_cache_bindings)
            root.run_all(clean_start=True)
            self.assertFalse(root._inspection_cache_bindings)
            self.assertTrue(root._stored_objects.get(hash_id))
            self.assertEqual(len(root.run_history), 2)


class CleanStartArtifactTests(unittest.TestCase):
    def test_disk_backed_constants_restore_values_and_retire_replaced_artifacts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], to_disk=True)
            root.add_block("count", 1).register_function(read_items, ["count"])
            root.run_all()
            root.set_constant_value("items", [8, 9], to_disk=True)
            root.set_constant_value("late", [3], to_disk=True)
            old_items = Path(root.manual_values["items"].file_path)
            old_late = Path(root.manual_values["late"].file_path)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [1])
            self.assertIsInstance(root.manual_values["items"], ArtifactRecord)
            self.assertEqual(root.get_value("count"), 1)
            self.assertNotIn("late", root.manual_values)
            self.assertFalse(old_items.exists())
            self.assertFalse(old_late.exists())


class CleanStartStudyTests(unittest.TestCase):
    def test_optuna_constant_uses_detached_trial_snapshot(self) -> None:
        try:
            import optuna
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            study = optuna.create_study(study_name="baseline", sampler=optuna.samplers.RandomSampler(seed=7))
            study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
            root.set_constant_value("study", study)
            root.run_all()
            current = root.get_constant_value("study")
            current.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
            self.assertEqual(len(current.trials), 2)
            root.run_all(clean_start=True)
            self.assertEqual(len(root.get_constant_value("study").trials), 1)
            root.run_all(clean_start=True)
            self.assertEqual(len(root.get_constant_value("study").trials), 1)


class CleanStartPreflightTests(unittest.TestCase):
    def test_restored_ancestor_config_collision_is_caught_before_mutation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"shared": 1}, Path(tmp) / "root")
            root.config.pop("shared")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("shared", 3)
            root.add_child_pipeline(child, 1)
            with self.assertRaisesRegex(RegistrationError, "conflicts with current registration"):
                root.snapshot_constants()
            self.assertIsNone(root._clean_constant_baseline)
            with self.assertRaisesRegex(RegistrationError, "conflicts with current registration"):
                root.run_all(clean_start=True)
            self.assertEqual(root.config, {})
            self.assertEqual(child.get_constant_value("shared"), 3)


def draw_from_generator(generator: np.random.Generator) -> int:
    return int(generator.integers(0, 100_000))


class CleanStartGeneratorTests(unittest.TestCase):
    def test_pipeline_owned_generator_is_restored_from_constant_baseline(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            external_generator = np.random.default_rng(1234)
            root.set_constant_value("generator", external_generator, copy=False)
            root.add_block("draw", 1).register_function(draw_from_generator, ["result"])
            root.set_seed(42)
            root.run_all()
            expected = root.get_value("result")
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("result"), expected)
            self.assertIsNot(root.manual_values["generator"], external_generator)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("result"), expected)


class SeededAttachmentTests(unittest.TestCase):
    def test_attaching_parallel_child_to_seeded_root_warns(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_seed(42)
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            block = child.add_block("parallel", 1)
            block.register_function(optional_draw, ["first"])
            block.register_function(always_true, ["second"])
            with patch.object(root.logger, "warning") as warning:
                root.add_child_pipeline(child, 1)
            self.assertTrue(any("may not be reproducible" in str(call) for call in warning.call_args_list))


class CleanStartDaskTests(unittest.TestCase):
    def test_managed_dask_constant_survives_original_parquet_retirement(self) -> None:
        try:
            import dask.dataframe as dd
            import pandas as pd
        except ImportError:
            self.skipTest("Dask DataFrame and pandas not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            source = dd.from_pandas(pd.DataFrame({"score": [1, 2, 3]}), npartitions=2)
            root.set_constant_value("frame", source, to_disk=True)
            root.run_all()
            old_file = Path(root.manual_values["frame"].file_path)
            updated = dd.from_pandas(pd.DataFrame({"score": [9]}), npartitions=1)
            root.set_constant_value("frame", updated, to_disk=True)
            self.assertFalse(old_file.exists())
            root.run_all(clean_start=True)
            restored = root.get_constant_value("frame")
            self.assertIsInstance(restored, dd.DataFrame)
            self.assertEqual(restored.compute()["score"].tolist(), [1, 2, 3])


class CleanStartStudyPersistenceTests(unittest.TestCase):
    def test_saved_study_baseline_restores_original_trials(self) -> None:
        try:
            import optuna
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            study = optuna.create_study(study_name="persisted_baseline")
            study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
            root.set_constant_value("study", study)
            root.run_all()
            root.save_pipeline(Path(tmp) / "bundle")
            loaded = PipelineHolder.load_pipeline(Path(tmp) / "bundle", forced_deleting=True, trust_project=True)
            loaded.get_constant_value("study").optimize(
                lambda trial: trial.suggest_float("x", 0, 1), n_trials=1,
            )
            loaded.run_all(clean_start=True)
            self.assertEqual(len(loaded.get_constant_value("study").trials), 1)


class ManagedStudyIdentityTests(unittest.TestCase):
    def _study(self, name: str, trials: int = 1):
        import optuna

        study = optuna.create_study(study_name=name)
        for _ in range(trials):
            study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
        return study

    def test_clean_start_keeps_managed_artifact_identity(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"))
            root.run_all()

            root.run_all(clean_start=True)
            record = root.manual_values["study"]
            self.assertIsInstance(record, ArtifactRecord)
            self.assertEqual(record.serializer, "optuna-study")
            self.assertEqual(len(root.get_constant_value("study").trials), 1)

    def test_repeated_clean_starts_preserve_physical_name_and_ownership(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"))
            root.run_all()
            original = dict(root.manual_values["study"].metadata)

            for _ in range(3):
                root.run_all(clean_start=True)
                record = root.manual_values["study"]
                self.assertIsInstance(record, ArtifactRecord)
                self.assertEqual(record.metadata["study_name"], original["study_name"])
                self.assertEqual(
                    record.metadata["original_study_name"],
                    original["original_study_name"],
                )
                self.assertEqual(
                    record.metadata["study_owner_kind"], "constant"
                )
                self.assertEqual(record.metadata["study_owner_key"], "root.study")
                self.assertEqual(len(root.get_constant_value("study").trials), 1)

    def test_reassign_after_clean_start_reuses_physical_study_name(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"))
            root.run_all()
            root.run_all(clean_start=True)
            physical = root.manual_values["study"].metadata["study_name"]

            root.set_constant_value("study", root.get_constant_value("study"))
            record = root.manual_values["study"]
            self.assertEqual(record.metadata["study_name"], physical)
            self.assertIsInstance(record, ArtifactRecord)
            self.assertEqual(record.serializer, "optuna-study")

    def test_trials_added_to_protected_study_getter_do_not_change_stored_constant(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"))
            root.run_all()
            root.run_all(clean_start=True)
            root.get_constant_value("study").optimize(
                lambda trial: trial.suggest_float("x", 0, 1), n_trials=1
            )
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            restored = loaded.get_constant_value("study")
            self.assertEqual(len(restored.trials), 1)
            self.assertIsInstance(loaded.manual_values["study"], ArtifactRecord)

    def test_shared_study_getter_trials_survive_save_and_load(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"), copy=False)
            root.run_all()
            root.run_all(clean_start=True)
            root.get_constant_value("study").optimize(
                lambda trial: trial.suggest_float("x", 0, 1), n_trials=1
            )
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            restored = loaded.get_constant_value("study")
            self.assertEqual(len(restored.trials), 2)
            self.assertIsInstance(loaded.manual_values["study"], ArtifactRecord)

    def test_shared_database_keeps_unrelated_studies(self) -> None:
        try:
            import optuna
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("first", self._study("first_study"))
            root.set_constant_value("second", self._study("second_study"))
            root.run_all()
            db_path = root.project_root / "optuna_studies.db"
            storage = f"sqlite:///{db_path}"
            external = optuna.create_study(study_name="external", storage=storage)
            external.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
            before_first = list(root.manual_values["first"].metadata.items())
            before_second = list(root.manual_values["second"].metadata.items())

            root.run_all(clean_start=True)

            self.assertEqual(
                list(root.manual_values["first"].metadata.items()), before_first
            )
            self.assertEqual(
                list(root.manual_values["second"].metadata.items()), before_second
            )
            external_after = optuna.load_study(
                study_name="external", storage=storage
            )
            self.assertEqual(len(external_after.trials), 1)

    def test_failed_managed_restore_rolls_back_sqlite_and_sidecar(self) -> None:
        try:
            import optuna  # noqa: F401
        except ImportError:
            self.skipTest("Optuna not installed")
        from mlpipelineholder.persistence.artifacts.store import ArtifactStore

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("study", self._study("baseline"))
            root.run_all()
            before_record = root.manual_values["study"]
            before_metadata = dict(before_record.metadata)
            before_trials = len(root.get_constant_value("study").trials)
            generation_dir = root.project_root / "artifacts" / "clean_baseline"

            real_save = ArtifactStore.save

            def fail_after_save(store: ArtifactStore, *args: Any, **kwargs: Any) -> Any:
                record = real_save(store, *args, **kwargs)
                if kwargs.get("variable_name") == "study":
                    raise RuntimeError("managed study commit failed")
                return record

            with patch.object(ArtifactStore, "save", fail_after_save):
                with self.assertRaisesRegex(RuntimeError, "managed study commit failed"):
                    root.run_all(clean_start=True)

            self.assertIs(root.manual_values["study"], before_record)
            self.assertEqual(
                dict(root.manual_values["study"].metadata), before_metadata
            )
            self.assertEqual(
                len(root.get_constant_value("study").trials), before_trials
            )
            self.assertTrue(Path(before_record.file_path).exists())
            self.assertFalse(
                list(generation_dir.glob("*")) if generation_dir.is_dir() else []
            )
            root.set_constant_value("study", root.get_constant_value("study"))
            self.assertEqual(
                root.manual_values["study"].metadata["study_name"],
                before_metadata["study_name"],
            )


class CleanStartInvalidCallTests(unittest.TestCase):
    def test_invalid_target_does_not_freeze_the_automatic_baseline(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            for method in ("run_block", "run_from", "run_until"):
                with self.subTest(method=method), self.assertRaises(RegistrationError):
                    getattr(root, method)("missing")
                self.assertIsNone(root._clean_constant_baseline)
            root.set_constant_value("items", [1])
            root.add_block("count", 1).register_function(read_items, ["count"])
            root.run_all()
            self.assertIn("items", root._clean_constant_baseline or {})


class CleanStartTorchModuleTests(unittest.TestCase):
    def test_pipeline_owned_torch_module_restores_original_parameters(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        def train(model: torch.nn.Linear) -> float:
            with torch.no_grad():
                model.weight.add_(1)
            return float(model.weight.item())
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            model = torch.nn.Linear(1, 1, bias=False)
            with torch.no_grad():
                model.weight.fill_(1)
            root.set_constant_value("model", model, copy=False)
            root.add_block("train", 1).register_function(train, ["value"])
            root.set_seed(42)
            root.run_all()
            self.assertEqual(root.get_value("value"), 2.0)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("value"), 2.0)
            self.assertIsNot(root.get_constant_value("model"), model)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_value("value"), 2.0)


class CleanStartConstantNameTests(unittest.TestCase):
    def test_snapshot_rejects_name_conflicting_with_original_config(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"value": 1}, Path(tmp) / "root")
            root.config.pop("value")
            root.set_constant_value("value", 2)
            with self.assertRaisesRegex(RegistrationError, "conflicts with current registration"):
                root.snapshot_constants()
            self.assertEqual(root.get_constant_value("value"), 2)


class CleanStartLegacyBaselineTests(unittest.TestCase):
    def test_legacy_placeholder_requires_replacement_before_clean_start(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            placeholder = RuntimeValueReference("Lock", "<lock>", "cannot restore")
            root.manual_values["legacy"] = placeholder
            root._clean_constant_baseline = {"legacy": pickle.dumps(placeholder)}  # pyright: ignore[reportAttributeAccessIssue]
            with self.assertRaisesRegex(RegistrationError, "unrestorable legacy baseline"):
                root.run_all(clean_start=True)
            self.assertIs(root.manual_values["legacy"], placeholder)
            root.set_constant_value("legacy", [1])
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertEqual(root.manual_values["legacy"], [1])


class PickleOnlyConfigValue:
    def __init__(self, value: int) -> None:
        self.value = value

    def __deepcopy__(self, memo: dict[int, object]) -> PickleOnlyConfigValue:
        raise TypeError("deepcopy unsupported")

    def __reduce__(self) -> tuple[object, tuple[int]]:
        return (PickleOnlyConfigValue, (self.value,))


class CleanBaselineDiskTests(unittest.TestCase):
    def test_pickle_only_config_preserves_constructor_compatibility(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"item": PickleOnlyConfigValue(1)}, Path(tmp) / "root")
            root.config["item"] = PickleOnlyConfigValue(5)
            root.run_all(clean_start=True)
            self.assertEqual(root.config["item"].value, 1)

    def test_disk_backed_snapshot_copies_artifact_without_loading(self) -> None:
        from mlpipelineholder.persistence.artifacts.store import ArtifactStore

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("data", b"x" * 2_000_000, to_disk=True)
            root.add_block("draw", 1).register_function(optional_draw, ["result"])
            with patch.object(ArtifactStore, "load", side_effect=AssertionError("loaded baseline")):
                root.run_all()
            entry = (root._clean_constant_baseline or {})["data"]
            self.assertEqual(entry["kind"], "artifact")
            baseline = _baseline_file(root.project_root / "clean_baseline", entry)
            self.assertTrue(baseline.is_file())
            self.assertEqual(baseline.stat().st_size, Path(root.manual_values["data"].file_path).stat().st_size)
            self.assertLess(len(pickle.dumps(root._serialize_payload())), 100_000)

    def test_staged_copy_failure_leaves_active_state_and_cleans_staging(self) -> None:
        from mlpipelineholder.persistence.artifacts.store import ArtifactStore

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"value": 1}, Path(tmp) / "root")
            root.set_constant_value("a", [1], to_disk=True)
            root.set_constant_value("b", [2], to_disk=True)
            root.add_block("draw", 1).register_function(optional_draw, ["result"])
            root.run_all()
            before = root.get_value("result")
            before_a = root.manual_values["a"]
            root.set_config("value", 9)
            copy_method = root.artifact_store.copy_artifact_file
            calls = 0

            def fail_second(*args: object, **kwargs: object) -> Path:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("copy failed")
                return copy_method(*args, **kwargs)  # type: ignore[arg-type]

            with patch.object(ArtifactStore, "copy_artifact_file", side_effect=fail_second):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    root.run_all(clean_start=True)
            self.assertEqual(root.get_value("result"), before)
            self.assertIs(root.manual_values["a"], before_a)
            self.assertEqual(root.get_config_value("value"), 9)
            self.assertFalse(list((root.project_root / "artifacts" / "clean_baseline").glob("*")))
            self.assertIsNone(root._gate_cleanup_predecided)

    def test_failed_manual_tree_snapshot_keeps_every_previous_file(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.set_constant_value("base", [1])
            child.set_constant_value("child_base", [2])
            root.add_child_pipeline(child, 1)
            root.snapshot_constants()
            before_root = dict(root._clean_constant_baseline or {})
            before_child = dict(child._clean_constant_baseline or {})
            root_file = _baseline_file(
                root.project_root / "clean_baseline", before_root["base"]
            )
            child_file = _baseline_file(
                child.project_root / "clean_baseline", before_child["child_base"]
            )
            original_root_bytes, original_child_bytes = root_file.read_bytes(), child_file.read_bytes()
            root.set_constant_value("base", [9])
            child.set_constant_value("child_base", [8])
            with patch.object(child, "_write_baseline_entry", side_effect=OSError("later child failed")):
                with self.assertRaisesRegex(RegistrationError, "later child failed"):
                    root.snapshot_constants()
            self.assertEqual(root._clean_constant_baseline, before_root)
            self.assertEqual(child._clean_constant_baseline, before_child)
            self.assertEqual(root_file.read_bytes(), original_root_bytes)
            self.assertEqual(child_file.read_bytes(), original_child_bytes)
            root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("base"), [1])
            self.assertEqual(child.get_constant_value("child_base"), [2])

    def test_commit_failure_restores_outputs_config_and_artifact(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"marker": 1}, Path(tmp) / "root")
            root.set_constant_value("items", [1], to_disk=True)
            block = root.add_block("count", 1)
            block.register_function(read_items, ["count"], save_to_disk=["count"])
            root.run_all()
            output_record = root.producer_outputs["count"]["count"]
            output_file = Path(output_record.file_path)
            root.set_config("marker", 9)
            original_invalidate = root._invalidate_all_outputs

            def fail_after_invalidation() -> None:
                original_invalidate()
                raise RuntimeError("commit failed")

            with patch.object(root, "_invalidate_all_outputs", side_effect=fail_after_invalidation):
                with self.assertRaisesRegex(RuntimeError, "commit failed"):
                    root.run_all(clean_start=True)
            self.assertTrue(output_file.exists())
            self.assertIs(root.producer_outputs["count"]["count"], output_record)
            self.assertEqual(root.get_value("count"), 1)
            self.assertEqual(root.get_config_value("marker"), 9)
            self.assertEqual(root.get_constant_value("items"), [1])
            self.assertIsNone(root._gate_cleanup_predecided)


class CleanBaselineLifecycleTests(unittest.TestCase):
    def test_publish_failure_rolls_back_all_pipeline_baselines(self) -> None:
        import os

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.set_constant_value("base", [1])
            child.set_constant_value("child_base", [2])
            root.add_child_pipeline(child, 1)
            root.snapshot_constants()
            root_entry = (root._clean_constant_baseline or {})["base"]
            child_entry = (child._clean_constant_baseline or {})["child_base"]
            root_file = _baseline_file(root.project_root / "clean_baseline", root_entry)
            child_file = _baseline_file(
                child.project_root / "clean_baseline", child_entry
            )
            previous_root, previous_child = root_file.read_bytes(), child_file.read_bytes()
            root.set_constant_value("base", [9])
            child.set_constant_value("child_base", [8])
            original_replace = os.replace

            def fail_child_publish(source: Path, destination: Path) -> None:
                if (
                    source.parent == child.metadata_root
                    and source.name.startswith(".clean-baseline-stage-")
                    and destination.parent
                    == child._clean_baseline_root / "generations"
                ):
                    raise OSError("promotion failed")
                original_replace(source, destination)

            with patch("mlpipelineholder.core.reproducibility.os.replace", side_effect=fail_child_publish):
                with self.assertRaisesRegex(OSError, "promotion failed"):
                    root.snapshot_constants()
            self.assertEqual(root_file.read_bytes(), previous_root)
            self.assertEqual(child_file.read_bytes(), previous_child)
            root.run_all(clean_start=True)
            self.assertEqual(root.manual_values["base"], [1])
            self.assertEqual(child.manual_values["child_base"], [2])

    def test_saved_baseline_files_relocate_and_outdated_bundle_files_clean_up(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("first", [1], to_disk=True)
            root.set_constant_value("second", [2])
            root.run_all()
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)
            old_file = _baseline_file(
                bundle / "clean_baseline",
                (root._clean_constant_baseline or {})["second"],
            )
            self.assertTrue(old_file.exists())
            root.manual_values.pop("second")
            root.snapshot_constants()
            root.save_pipeline(bundle, cleanup="auto")
            self.assertFalse(old_file.exists())
            loaded = PipelineHolder.load_pipeline(bundle, forced_deleting=True, trust_project=True)
            loaded.set_constant_value("first", [9], to_disk=True)
            loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_constant_value("first"), [1])
            self.assertIsInstance(loaded.manual_values["first"], ArtifactRecord)

    def test_prior_torch_warn_only_setting_survives_seeded_run(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch not installed")
        previous_mode = torch.are_deterministic_algorithms_enabled()
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            with TemporaryDirectory() as tmp:
                root = PipelineHolder("root", {}, Path(tmp) / "root")
                root.add_block("draw", 1).register_function(torch_draw, ["value"])
                root.set_seed(7, deterministic_torch=True)
                root.run_all(clean_start=True)
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertTrue(torch.is_deterministic_algorithms_warn_only_enabled())
        finally:
            torch.use_deterministic_algorithms(previous_mode, warn_only=previous_warn_only)

    def test_optuna_sampler_resumes_at_identical_next_trial(self) -> None:
        try:
            import optuna
        except ImportError:
            self.skipTest("Optuna not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            study = optuna.create_study(study_name="sampler_baseline", sampler=optuna.samplers.RandomSampler(seed=17))
            objective = lambda trial: trial.suggest_float("x", 0, 1)
            study.optimize(objective, n_trials=1)
            root.set_constant_value("study", study)
            root.run_all()
            current = root.get_constant_value("study")
            current.optimize(objective, n_trials=1)
            expected = current.trials[1].params["x"]
            root.run_all(clean_start=True)
            restored = root.get_constant_value("study")
            restored.optimize(objective, n_trials=1)
            self.assertEqual(restored.trials[1].params["x"], expected)


class CleanBaselineFailureTests(unittest.TestCase):
    def test_sibling_capture_failure_keeps_ordinary_run_usable(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.set_constant_value("valid", [1])
            child.set_constant_value("unrestorable", Lock(), copy=False)
            root.add_block("draw", 1).register_function(optional_draw, ["value"])
            root.add_child_pipeline(child, 2)
            root.run_all()
            self.assertIsNotNone(root.get_value("value"))
            self.assertIsNone(root._clean_constant_baseline)
            self.assertIsNone(child._clean_constant_baseline)
            self.assertFalse(list(root.metadata_root.glob(".clean-baseline-stage-*")))
            with self.assertRaisesRegex(RegistrationError, "Clean baseline unavailable"):
                root.run_all(clean_start=True)
            child.set_constant_value("unrestorable", [2])
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertEqual(child.get_constant_value("unrestorable"), [2])

    def test_child_commit_failure_restores_parent_mirror_and_sibling(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            sibling = PipelineHolder("sibling", {}, Path(tmp) / "sibling")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["child_result"])
            sibling.add_block("draw", 1).register_function(optional_draw, ["sibling_result"])
            root.add_child_pipeline(child, 1)
            root.add_child_pipeline(sibling, 2)
            root.run_all()
            prior_child = child.get_value("child_result")
            prior_sibling = sibling.get_value("sibling_result")
            prior_mirror = dict(root.producer_outputs.get("child", {}))
            real_invalidate = child._invalidate_all_outputs

            def fail_after_clear() -> None:
                real_invalidate()
                raise RuntimeError("child clear failed")

            with patch.object(child, "_invalidate_all_outputs", side_effect=fail_after_clear):
                with self.assertRaisesRegex(RuntimeError, "child clear failed"):
                    child.run_all(clean_start=True)
            self.assertEqual(child.get_value("child_result"), prior_child)
            self.assertEqual(sibling.get_value("sibling_result"), prior_sibling)
            self.assertEqual(root.producer_outputs.get("child", {}), prior_mirror)
            self.assertIsNone(child._gate_cleanup_predecided)

    def test_loaded_legacy_byte_baseline_does_not_silently_recapture(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            root.run_all()
            root._clean_constant_baseline = {"items": pickle.dumps([1])}  # pyright: ignore[reportAttributeAccessIssue]
            root.set_constant_value("items", [9])
            root.save_pipeline(Path(tmp) / "bundle")
            loaded = PipelineHolder.load_pipeline(Path(tmp) / "bundle", forced_deleting=True, trust_project=True)
            with self.assertRaisesRegex(RegistrationError, "unrestorable legacy baseline"):
                loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_constant_value("items"), [9])


class CleanBaselineLazyInputTests(unittest.TestCase):
    def test_in_memory_dask_graph_snapshots_underlying_external_files(self) -> None:
        import shutil
        try:
            import dask.dataframe as dd
            import pandas as pd
        except ImportError:
            self.skipTest("Dask DataFrame and pandas not installed")
        with TemporaryDirectory() as tmp:
            source_path = Path(tmp) / "external"
            dd.from_pandas(pd.DataFrame({"score": [1, 2, 3]}), npartitions=2).to_parquet(source_path)
            lazy = dd.read_parquet(source_path)
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("frame", lazy, copy=False)
            root.snapshot_constants()
            manifest = (root._clean_constant_baseline or {})["frame"]
            self.assertEqual(manifest["kind"], "dask")
            shutil.rmtree(source_path)
            root.run_all(clean_start=True)
            restored = root.get_constant_value("frame")
            self.assertIsInstance(restored, dd.DataFrame)
            self.assertEqual(restored.compute()["score"].tolist(), [1, 2, 3])


class CleanBaselineDaskLifetimeTests(unittest.TestCase):
    def _frame(self, values: list[int]):
        import dask.dataframe as dd
        import pandas as pd

        return dd.from_pandas(pd.DataFrame({"score": values}), npartitions=max(1, len(values)))

    def test_restored_dask_graph_survives_baseline_replacement(self) -> None:
        try:
            import dask.dataframe as dd
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("frame", self._frame([1, 2, 3]), copy=False)
            root.run_all()
            root.run_all(clean_start=True)
            live = root.get_constant_value("frame")
            self.assertIsInstance(live, dd.DataFrame)

            root.snapshot_constants()
            root.snapshot_constants()

            self.assertEqual(live.compute()["score"].tolist(), [1, 2, 3])
            self.assertEqual(
                root.get_constant_value("frame").compute()["score"].tolist(), [1, 2, 3]
            )

    def test_restored_dask_graph_is_independent_of_baseline_order_and_reuse(self) -> None:
        try:
            import dask.dataframe as dd
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("first", [1])
            root.set_constant_value("frame", self._frame([1, 2, 3]), copy=False)
            root.run_all()
            root.run_all(clean_start=True)
            live = root.get_constant_value("frame")

            root.manual_values.pop("first")
            root.snapshot_constants()
            root.set_constant_value("other", self._frame([9]), copy=False)
            root.snapshot_constants()

            self.assertIsInstance(live, dd.DataFrame)
            self.assertEqual(live.compute()["score"].tolist(), [1, 2, 3])
            self.assertEqual(
                root.get_constant_value("frame").compute()["score"].tolist(), [1, 2, 3]
            )
            self.assertEqual(
                root.get_constant_value("other").compute()["score"].tolist(), [9]
            )

    def test_dask_generation_survives_save_load_and_clean_start(self) -> None:
        try:
            import dask.dataframe as dd
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("frame", self._frame([1, 2, 3]), copy=False)
            root.run_all()
            root.run_all(clean_start=True)
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            self.assertEqual(
                loaded.get_constant_value("frame").compute()["score"].tolist(),
                [1, 2, 3],
            )
            loaded.run_all(clean_start=True)
            restored = loaded.get_constant_value("frame")
            self.assertIsInstance(restored, dd.DataFrame)
            self.assertEqual(restored.compute()["score"].tolist(), [1, 2, 3])

    def test_orphaned_restored_dask_generation_is_cleaned_on_save(self) -> None:
        try:
            import dask.dataframe as dd  # noqa: F401
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("frame", self._frame([1, 2, 3]), copy=False)
            root.run_all()
            root.run_all(clean_start=True)
            record = root.manual_values.pop("frame")
            root.para_value_dict.pop("frame", None)
            root.artifact_registry.pop("frame", None)
            generation = Path(record.file_path)
            self.assertTrue(generation.is_dir())

            root.save_pipeline(cleanup="auto")

            self.assertFalse(generation.exists())

    def test_failed_dask_generation_copy_preserves_live_value(self) -> None:
        try:
            import dask.dataframe as dd
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        from mlpipelineholder.persistence.artifacts.store import ArtifactStore

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("frame", self._frame([1, 2, 3]), copy=False)
            root.run_all()
            root.set_constant_value("frame", self._frame([9]), copy=False)
            previous = root.get_constant_value("frame")
            with patch.object(
                ArtifactStore, "copy_artifact_file", side_effect=OSError("copy failed")
            ):
                with self.assertRaisesRegex(OSError, "copy failed"):
                    root.run_all(clean_start=True)

            self.assertEqual(previous.compute()["score"].tolist(), [9])
            self.assertEqual(
                root.get_constant_value("frame").compute()["score"].tolist(), [9]
            )
            self.assertFalse(
                list((root.project_root / "artifacts" / "clean_baseline").glob("*"))
            )


class CleanBaselineSafetyTests(unittest.TestCase):
    def _root_with_baseline(self, tmp: str) -> PipelineHolder:
        root = PipelineHolder("root", {}, Path(tmp) / "root")
        root.set_constant_value("items", [1])
        root.add_block("count", 1).register_function(read_items, ["count"])
        root.run_all()
        return root

    def test_symlinked_baseline_root_is_rejected(self) -> None:
        import shutil

        with TemporaryDirectory() as tmp:
            root = self._root_with_baseline(tmp)
            baseline_root = root.project_root / "clean_baseline"
            external = Path(tmp) / "external"
            shutil.move(str(baseline_root), str(external))
            baseline_root.symlink_to(external, target_is_directory=True)

            with self.assertRaisesRegex(RegistrationError, "symlink"):
                root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [1])

    def test_traversal_baseline_filename_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            root = self._root_with_baseline(tmp)
            root._clean_constant_baseline = {  # pyright: ignore[reportAttributeAccessIssue]
                "items": {"kind": "pickle", "file": "../escape.bin"}
            }
            with self.assertRaisesRegex(RegistrationError, "unsafe baseline file name"):
                root.run_all(clean_start=True)

    def test_symlinked_baseline_file_is_rejected(self) -> None:
        with TemporaryDirectory() as tmp:
            root = self._root_with_baseline(tmp)
            entry = (root._clean_constant_baseline or {})["items"]
            source = _baseline_file(root.project_root / "clean_baseline", entry)
            external = Path(tmp) / "external.bin"
            external.write_bytes(b"payload")
            source.unlink()
            source.symlink_to(external)

            with self.assertRaisesRegex(RegistrationError, "symlink"):
                root.run_all(clean_start=True)

    def test_symlink_inside_dataset_baseline_is_rejected(self) -> None:
        try:
            import dask.dataframe as dd
            import pandas as pd
        except ImportError:
            self.skipTest("Dask DataFrame not installed")
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value(
                "frame",
                dd.from_pandas(pd.DataFrame({"score": [1, 2, 3]}), npartitions=1),
                copy=False,
            )
            root.run_all()
            entry = (root._clean_constant_baseline or {})["frame"]
            dataset = _baseline_file(root.project_root / "clean_baseline", entry)
            (dataset / "linked.parquet").symlink_to(Path(tmp) / "outside")

            with self.assertRaisesRegex(RegistrationError, "contains a symlink"):
                root.run_all(clean_start=True)

    def test_load_reconciles_interrupted_publication(self) -> None:
        import os

        with TemporaryDirectory() as tmp:
            root = self._root_with_baseline(tmp)
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)
            baseline_root = bundle / "clean_baseline"
            backup = bundle / "metadata" / ".clean-baseline-previous"
            os.replace(baseline_root, backup)
            baseline_root.mkdir()
            (baseline_root / "partial.bin").write_bytes(b"partial")

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )

            self.assertEqual(loaded.get_constant_value("items"), [1])
            loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_value("count"), 1)

    def test_interrupted_publication_restores_previous_baseline(self) -> None:
        import os

        with TemporaryDirectory() as tmp:
            root = self._root_with_baseline(tmp)
            baseline_root = root.project_root / "clean_baseline"
            backup = root.metadata_root / ".clean-baseline-previous"
            os.replace(baseline_root, backup)
            baseline_root.mkdir()
            (baseline_root / "uncommitted.bin").write_bytes(b"partial")
            staging = root.metadata_root / ".clean-baseline-stage-orphan"
            staging.mkdir()
            (staging / "orphan.bin").write_bytes(b"orphan")

            root.run_all(clean_start=True)

            self.assertEqual(root.get_constant_value("items"), [1])
            self.assertTrue(
                _baseline_file(
                    baseline_root,
                    (root._clean_constant_baseline or {})["items"],
                ).exists()
            )
            self.assertFalse(backup.exists())
            self.assertFalse(staging.exists())


    def test_identical_filenames_with_different_contents_use_the_saved_generation(self) -> None:
        import shutil

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            root.add_block("count", 1).register_function(read_items, ["count"])
            root.run_all()
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)
            old_entry = dict((root._clean_constant_baseline or {})["items"])

            root.set_constant_value("items", [2])
            root.snapshot_constants()
            new_entry = (root._clean_constant_baseline or {})["items"]
            self.assertEqual(new_entry["file"], old_entry["file"])
            old_file = _baseline_file(bundle / "clean_baseline", old_entry)
            new_source = _baseline_file(
                root.project_root / "clean_baseline", new_entry
            )
            self.assertNotEqual(old_file.read_bytes(), new_source.read_bytes())

            # Simulate a crash after promoting the new generation but before the
            # new manifest was saved: the bundle payload still points at G1.
            shutil.copytree(
                new_source.parent,
                bundle / "clean_baseline" / "generations" / new_entry["generation"],
            )
            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            self.assertEqual(loaded.get_constant_value("items"), [1])
            loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_value("count"), 1)

    def test_root_and_child_half_published_snapshot_uses_saved_generations(self) -> None:
        import shutil

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.set_constant_value("base", [1])
            child.set_constant_value("child_base", [2])
            root.add_child_pipeline(child, 1)
            bundle = Path(tmp) / "bundle"
            root.save_pipeline(bundle)

            root.set_constant_value("base", [9])
            child.set_constant_value("child_base", [8])
            _, root_staging, root_generation = root._stage_constant_baseline()
            _, child_staging, _ = child._stage_constant_baseline()
            shutil.move(
                str(root_staging),
                str(bundle / "clean_baseline" / "generations" / root_generation),
            )
            child_metadata = bundle / "children" / "child" / "metadata"
            child_metadata.mkdir(parents=True, exist_ok=True)
            shutil.move(str(child_staging), str(child_metadata / child_staging.name))

            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )

            self.assertEqual(loaded.get_constant_value("base"), [1])
            loaded_child = loaded.get_child_pipeline("child")
            self.assertEqual(loaded_child.get_constant_value("child_base"), [2])
            self.assertFalse(list(loaded_child.metadata_root.glob(".clean-baseline-stage-*")))
            loaded.run_all(clean_start=True)
            self.assertEqual(loaded.get_constant_value("base"), [1])
            self.assertEqual(loaded_child.get_constant_value("child_base"), [2])


class CleanBaselineRollbackErrorTests(unittest.TestCase):
    def test_output_restore_failure_still_restores_runtime_state(self) -> None:
        import shutil as shutil_module

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"marker": 1}, Path(tmp) / "root")
            root.set_constant_value("items", [1], to_disk=True)
            block = root.add_block("count", 1)
            block.register_function(read_items, ["count"], save_to_disk=["count"])
            root.run_all()
            before_record = root.producer_outputs["count"]["count"]
            root.set_config("marker", 9)

            real_invalidate = root._invalidate_all_outputs

            def fail_after_clear() -> None:
                real_invalidate()
                raise RuntimeError("commit failed")

            real_copy2 = shutil_module.copy2

            def fail_backup_copy(source, destination, *args, **kwargs):
                if Path(source).name.startswith("output_"):
                    raise OSError("rollback copy failed")
                return real_copy2(source, destination, *args, **kwargs)

            with (
                patch.object(
                    root, "_invalidate_all_outputs", side_effect=fail_after_clear
                ),
                patch(
                    "mlpipelineholder.core.reproducibility.shutil.copy2",
                    side_effect=fail_backup_copy,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "commit failed") as raised:
                    root.run_all(clean_start=True)

            self.assertIs(root.producer_outputs["count"]["count"], before_record)
            self.assertEqual(root.get_config_value("marker"), 9)
            self.assertIsNone(root._gate_cleanup_predecided)
            notes = getattr(raised.exception, "__notes__", [])
            self.assertTrue(any("rollback copy failed" in note for note in notes))
            self.assertTrue(
                list(
                    (root.project_root / "artifacts").rglob(
                        ".*.rollback-*"
                    )
                )
            )


class CleanBaselineRetryTests(unittest.TestCase):
    @staticmethod
    def _flaky_writer(target: Any, error: BaseException):
        original = target._write_baseline_entry
        state = {"calls": 0}

        def write(*args: Any, **kwargs: Any) -> Any:
            state["calls"] += 1
            if state["calls"] == 1:
                raise error
            return original(*args, **kwargs)

        return write, state

    def test_failure_classification_uses_the_original_chain(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            classify = root._baseline_failure_is_retryable
            self.assertTrue(classify(OSError(errno.ENOSPC, "full")))
            self.assertTrue(classify(OSError(errno.EIO, "io")))
            self.assertTrue(classify(TimeoutError("timeout")))
            self.assertTrue(classify(ConnectionError("network")))
            self.assertTrue(classify(MemoryError()))
            self.assertFalse(classify(OSError(errno.EACCES, "denied")))
            self.assertFalse(classify(FileNotFoundError(errno.ENOENT, "missing")))
            self.assertFalse(classify(TypeError("bad")))
            self.assertFalse(classify(ValueError("bad")))

            class LockedError(sqlite3.OperationalError):
                sqlite_errorcode = 5

            class LockedExtendedError(sqlite3.OperationalError):
                sqlite_errorcode = 261

            class FailedError(sqlite3.OperationalError):
                sqlite_errorcode = 1

            self.assertTrue(classify(LockedError("locked")))
            self.assertTrue(classify(LockedExtendedError("busy")))
            self.assertFalse(classify(FailedError("no such table")))
            self.assertFalse(classify(sqlite3.OperationalError("no code")))

            try:
                try:
                    raise OSError(errno.ENOSPC, "full")
                except OSError as cause:
                    raise ValueError("wrapped") from cause
            except ValueError as exc:
                self.assertTrue(classify(exc))

    def test_transient_failure_retries_after_execution_and_warns(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("mutate", 1).register_function(mutate_items, ["count"])
            writer, state = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()

            self.assertEqual(root.get_value("count"), 2)
            self.assertIsNone(root._clean_constant_baseline)
            self.assertTrue(root._clean_baseline_retryable)
            self.assertEqual(root._clean_baseline_attempts, 1)
            self.assertEqual(state["calls"], 1)

            with patch.object(root.logger, "warning") as warning:
                root.run_all()

            self.assertIsNotNone(root._clean_constant_baseline)
            self.assertEqual(root._clean_baseline_attempts, 0)
            self.assertFalse(root._clean_baseline_retryable)
            entry = (root._clean_constant_baseline or {})["items"]
            with _baseline_file(root.project_root / "clean_baseline", entry).open("rb") as handle:
                self.assertEqual(pickle.load(handle), [1, 2])
            messages = [str(call) for call in warning.call_args_list]
            self.assertTrue(
                any(
                    "Automatic baseline capture succeeded" in message
                    and "items" in message
                    for message in messages
                ),
                messages,
            )

    def test_owner_scoped_marker_and_warning_for_child_consumption(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.add_block("consume", 1).register_function(mutate_items, ["count"])
            root.add_child_pipeline(child, 1)
            writer, state = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertEqual(root._pending_shared_constant_accesses, {"items"})
            self.assertEqual(child._pending_shared_constant_accesses, set())

            with patch.object(root.logger, "warning") as warning:
                root.run_all()
            self.assertEqual(root._pending_shared_constant_accesses, set())
            self.assertEqual(state["calls"], 1)
            messages = [str(call) for call in warning.call_args_list]
            self.assertTrue(
                any("root" in message and "items" in message for message in messages),
                messages,
            )
            entry = (root._clean_constant_baseline or {})["items"]
            with _baseline_file(root.project_root / "clean_baseline", entry).open("rb") as handle:
                self.assertEqual(pickle.load(handle), [1, 2])

    def test_failed_argument_preparation_does_not_mark_exposure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("consume", 1).register_function(
                consume_with_missing, ["out"]
            )
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                with self.assertRaises(Exception):
                    root.run_all()
            self.assertEqual(root._pending_shared_constant_accesses, set())

    def test_failed_function_and_expression_retain_exposure_markers(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("failing", 1).register_function(
                mutate_items_then_fail, ["out"]
            )
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                with self.assertRaises(Exception):
                    root.run_all()
            self.assertIn("items", root._pending_shared_constant_accesses)

            expression_root = PipelineHolder("expr-root", {}, Path(tmp) / "expr")
            expression_root.set_constant_value("payload", {"items": [1]}, copy=False)
            expression_root.add_block("expr", 1).register_expression(
                "result = (payload['items'].append(2), 1 / 0)[0]"
            )
            expr_writer, _ = self._flaky_writer(
                expression_root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(expression_root, "_write_baseline_entry", side_effect=expr_writer):
                with self.assertRaises(Exception):
                    expression_root.run_all()
            self.assertIn("payload", expression_root._pending_shared_constant_accesses)

    def test_getter_inside_execution_marks_but_outside_does_not(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.set_constant_value("other", [1], copy=False)
            self.assertEqual(root._pending_shared_constant_accesses, set())
            root.get_constant_value("other")
            self.assertEqual(root._pending_shared_constant_accesses, set())

            def read_constant() -> int:
                return len(root.get_constant_value("items"))

            root.add_block("getter", 1).register_function(read_constant, ["out"])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertEqual(root._pending_shared_constant_accesses, {"items"})

    def test_replacement_and_removal_clear_markers_and_failed_replace_preserves(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("mutate", 1).register_function(mutate_items, ["count"])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertIn("items", root._pending_shared_constant_accesses)

            class Uncopyable:
                def __deepcopy__(self, memo: Any) -> Any:
                    raise TypeError("cannot copy")

            with self.assertRaises(PersistenceError):
                root.set_constant_value("items", Uncopyable())
            self.assertIn("items", root._pending_shared_constant_accesses)
            root.set_constant_value("items", [2], copy=False)
            self.assertEqual(root._pending_shared_constant_accesses, set())

    def test_replacement_preserves_existing_baseline_semantics(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.snapshot_constants()
            root.set_constant_value("items", [2], copy=False)
            self.assertEqual(root._pending_shared_constant_accesses, set())
            root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [1])

    def test_explicit_snapshot_clears_markers_without_automatic_warning(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("mutate", 1).register_function(mutate_items, ["count"])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertIn("items", root._pending_shared_constant_accesses)
            with patch.object(root.logger, "warning") as warning:
                root.snapshot_constants()
            self.assertEqual(root._pending_shared_constant_accesses, set())
            messages = [str(call) for call in warning.call_args_list]
            self.assertFalse(
                any("Automatic baseline capture succeeded" in message for message in messages)
            )

    def test_pending_markers_survive_save_and_load(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = PipelineHolder("root", {}, tmp_path / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("mutate", 1).register_function(mutate_items, ["count"])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertIn("items", root._pending_shared_constant_accesses)
            bundle = tmp_path / "bundle"
            root.save_pipeline(bundle)
            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            self.assertEqual(loaded._pending_shared_constant_accesses, {"items"})
            with patch.object(loaded.logger, "warning") as warning:
                loaded.run_all()
            self.assertEqual(loaded._pending_shared_constant_accesses, set())
            messages = [str(call) for call in warning.call_args_list]
            self.assertTrue(
                any("Automatic baseline capture succeeded" in message for message in messages),
                messages,
            )

    def test_clean_start_restores_copy_policy(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertTrue(root._constant_copy_policies["items"])
            root.set_constant_value("items", [2])
            root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [1])
            self.assertTrue(root._constant_copy_policies["items"])

    def test_transient_retry_captures_mutated_copy_false_constant(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.add_block("mutate", 1).register_function(mutate_items, ["count"])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            with patch.object(root.logger, "warning"):
                root.run_all()
            entry = (root._clean_constant_baseline or {})["items"]
            with _baseline_file(root.project_root / "clean_baseline", entry).open("rb") as handle:
                self.assertEqual(pickle.load(handle), [1, 2])

    def test_transient_retry_attempts_are_bounded(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])

            def fail(*args: Any, **kwargs: Any) -> Any:
                state["calls"] += 1
                raise OSError(errno.ENOSPC, "temporary disk full")

            state = {"calls": 0}
            with (
                patch.object(root, "_write_baseline_entry", side_effect=fail),
                patch.object(root.logger, "warning") as warning,
            ):
                for _ in range(4):
                    root.run_all()

            self.assertEqual(state["calls"], 3)
            self.assertEqual(root._clean_baseline_attempts, 3)
            self.assertFalse(root._clean_baseline_retryable)
            self.assertIn("retry limit reached", root._clean_baseline_error or "")
            self.assertLessEqual(warning.call_count, 2)

    def test_permanent_failure_is_not_retried(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("bad", Lock(), copy=False)
            calls = {"count": 0}

            def fail(*args: Any, **kwargs: Any) -> Any:
                calls["count"] += 1
                raise TypeError("not serializable")

            with patch.object(root, "_write_baseline_entry", side_effect=fail):
                root.run_all()
                root.run_all()

            self.assertEqual(calls["count"], 1)
            self.assertEqual(root._clean_baseline_attempts, 1)
            self.assertFalse(root._clean_baseline_retryable)
            self.assertIn("TypeError", root._clean_baseline_error or "")

    def test_required_clean_start_retries_transient_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            writer, state = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                record = root.run_all(clean_start=True)

            self.assertEqual(record.status, "success")
            self.assertEqual(state["calls"], 2)
            self.assertIsNotNone(root._clean_constant_baseline)
            self.assertEqual(root._clean_baseline_attempts, 0)
            self.assertFalse(root._clean_baseline_retryable)

    def test_required_clean_start_rejects_permanent_failure(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("bad", Lock(), copy=False)
            calls = {"count": 0}
            original = root._write_baseline_entry

            def write(*args: Any, **kwargs: Any) -> Any:
                calls["count"] += 1
                return original(*args, **kwargs)

            with patch.object(root, "_write_baseline_entry", side_effect=write):
                with self.assertRaisesRegex(RegistrationError, "Clean baseline unavailable"):
                    root.run_all(clean_start=True)

            self.assertEqual(calls["count"], 1)
            self.assertEqual(root._clean_baseline_attempts, 1)
            self.assertFalse(root._clean_baseline_retryable)

    def test_transient_child_failure_does_not_touch_healthy_baselines(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = PipelineHolder("root", {"root_cfg": 0}, tmp_path / "root")
            root.set_constant_value("root_items", [1])
            child_a = PipelineHolder("a", {}, tmp_path / "a")
            child_a.set_constant_value("items", [1])
            child_a.add_block("count", 1).register_function(read_items, ["count"])
            root.add_child_pipeline(child_a, 1)
            root.run_all()
            root_baseline = dict(root._clean_constant_baseline or {})
            a_baseline = dict(child_a._clean_constant_baseline or {})

            child_b = PipelineHolder("b", {}, tmp_path / "b")
            child_b.set_constant_value("b_items", [2])
            root.add_child_pipeline(child_b, 2)
            writer, state = self._flaky_writer(
                child_b, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(child_b, "_write_baseline_entry", side_effect=writer):
                root.run_all()

            self.assertIsNone(child_b._clean_constant_baseline)
            self.assertTrue(child_b._clean_baseline_retryable)
            self.assertEqual(child_b._clean_baseline_attempts, 1)
            self.assertIsNotNone(child_b._clean_baseline_error)
            self.assertIsNone(root._clean_baseline_error)
            self.assertIsNone(child_a._clean_baseline_error)
            self.assertEqual(root._clean_constant_baseline, root_baseline)
            self.assertEqual(child_a._clean_constant_baseline, a_baseline)
            self.assertEqual(state["calls"], 1)

            root.run_all()
            self.assertIsNotNone(child_b._clean_constant_baseline)
            self.assertEqual(child_b._clean_baseline_attempts, 0)
            self.assertEqual(root._clean_constant_baseline, root_baseline)
            self.assertEqual(child_a._clean_constant_baseline, a_baseline)

    def test_retry_state_round_trips_and_missing_fields_default_non_retryable(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root = PipelineHolder("root", {}, tmp_path / "root")
            root.set_constant_value("items", [1])
            writer, _ = self._flaky_writer(
                root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(root, "_write_baseline_entry", side_effect=writer):
                root.run_all()
            self.assertTrue(root._clean_baseline_retryable)
            self.assertEqual(root._clean_baseline_attempts, 1)
            saved_error = root._clean_baseline_error

            bundle = tmp_path / "bundle"
            root.save_pipeline(bundle)
            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            self.assertTrue(loaded._clean_baseline_retryable)
            self.assertEqual(loaded._clean_baseline_attempts, 1)
            self.assertEqual(loaded._clean_baseline_error, saved_error)
            loaded.run_all()
            self.assertIsNotNone(loaded._clean_constant_baseline)
            self.assertEqual(loaded._clean_baseline_attempts, 0)
            self.assertFalse(loaded._clean_baseline_retryable)

            legacy_root = PipelineHolder("root", {}, tmp_path / "legacy_root")
            legacy_root.set_constant_value("items", [1])
            legacy_writer, _ = self._flaky_writer(
                legacy_root, OSError(errno.ENOSPC, "temporary disk full")
            )
            with patch.object(legacy_root, "_write_baseline_entry", side_effect=legacy_writer):
                legacy_root.run_all()
            legacy_bundle = tmp_path / "legacy_bundle"
            legacy_root.save_pipeline(legacy_bundle)
            state_path = legacy_bundle / "pipeline_state.pkl"
            payload = pickle.loads(state_path.read_bytes())
            payload.pop("clean_baseline_retryable", None)
            payload.pop("clean_baseline_attempts", None)
            state_path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            legacy_loaded = PipelineHolder.load_pipeline(
                legacy_bundle, forced_deleting=True, trust_project=True
            )
            self.assertFalse(legacy_loaded._clean_baseline_retryable)
            self.assertEqual(legacy_loaded._clean_baseline_attempts, 0)


class CleanBaselineValidationTests(unittest.TestCase):
    def _saved_payload(
        self,
        tmp_path: Path,
        *,
        with_child: bool = False,
    ) -> tuple[Path, Path, PipelineHolder]:
        root = PipelineHolder("root", {}, tmp_path / "root")
        root.set_constant_value("items", [1])
        if with_child:
            child = PipelineHolder("child", {}, tmp_path / "child")
            child.set_constant_value("child_items", [2])
            root.add_child_pipeline(child, 1)
        root.snapshot_constants()
        bundle = tmp_path / "bundle"
        root.save_pipeline(bundle)
        return bundle, bundle / "pipeline_state.pkl", root

    def test_invalid_persisted_retry_states_are_rejected(self) -> None:
        cases = [
            {"clean_baseline_attempts": 1, "clean_baseline_error": None},
            {"clean_baseline_retryable": True, "clean_baseline_error": None},
            {
                "clean_baseline_retryable": True,
                "clean_baseline_attempts": 3,
                "clean_baseline_error": "failure",
            },
            {"clean_baseline_error": "   ", "clean_baseline_attempts": 0},
        ]
        for index, updates in enumerate(cases):
            with self.subTest(index=index):
                with TemporaryDirectory() as tmp:
                    bundle, state_path, _ = self._saved_payload(Path(tmp))
                    original = state_path.read_bytes()
                    payload = pickle.loads(original)
                    payload.update(updates)
                    state_path.write_bytes(
                        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                    )
                    with self.assertRaises(PersistenceError):
                        PipelineHolder.load_pipeline(
                            bundle, forced_deleting=True, trust_project=True
                        )

    def test_legitimate_recovery_states_remain_loadable(self) -> None:
        cases = [
            {
                "clean_baseline_error": "publication recovery failed",
                "clean_baseline_attempts": 0,
                "clean_baseline_retryable": False,
            },
            {
                "clean_baseline_error": "retryable failure",
                "clean_baseline_attempts": 1,
                "clean_baseline_retryable": True,
            },
            {
                "clean_baseline_error": "recovery failed with baseline present",
                "clean_baseline_attempts": 0,
                "clean_baseline_retryable": False,
            },
        ]
        for index, updates in enumerate(cases):
            with self.subTest(index=index):
                with TemporaryDirectory() as tmp:
                    bundle, state_path, _ = self._saved_payload(Path(tmp))
                    payload = pickle.loads(state_path.read_bytes())
                    payload.update(updates)
                    state_path.write_bytes(
                        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                    )
                    loaded = PipelineHolder.load_pipeline(
                        bundle, forced_deleting=True, trust_project=True
                    )
                    self.assertEqual(loaded.get_constant_value("items"), [1])

    def test_invalid_persisted_child_baseline_rejects_entire_load(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bundle, state_path, root = self._saved_payload(tmp_path, with_child=True)
            work_root = root.project_root
            payload = pickle.loads(state_path.read_bytes())
            child_payload = payload["nodes"][0]["payload"]
            child_payload.update(
                {
                    "clean_baseline_attempts": 1,
                    "clean_baseline_error": None,
                    "clean_baseline_retryable": False,
                }
            )
            state_path.write_bytes(
                pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            )
            with self.assertRaises(PersistenceError):
                PipelineHolder.load_pipeline(
                    bundle, forced_deleting=True, trust_project=True
                )
            self.assertTrue(work_root.exists())

    def test_invalid_runtime_retry_state_blocks_clean_start_before_mutation(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1])
            root.set_configs({})
            root.snapshot_constants()
            root.set_constant_value("items", [2])
            root._clean_baseline_attempts = 1
            root._clean_baseline_error = None
            with self.assertRaisesRegex(RegistrationError, "Invalid clean baseline state"):
                root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [2])

    def test_child_clean_start_ignores_runtime_invalid_sibling(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["count"])
            sibling = PipelineHolder("sibling", {}, Path(tmp) / "sibling")
            sibling.set_constant_value("sibling_items", [3])
            child.snapshot_constants()
            sibling.snapshot_constants()
            root.add_child_pipeline(child, 1)
            root.add_child_pipeline(sibling, 2)
            sibling._clean_baseline_attempts = 1
            sibling._clean_baseline_error = None
            child.set_constant_value("items", [9])
            child.run_all(clean_start=True)
            self.assertEqual(child.get_constant_value("items"), [1])
            self.assertEqual(sibling._clean_baseline_attempts, 1)

    def test_missing_required_baseline_raises_before_restoration(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [2])
            root._clean_constant_baseline = None
            with patch.object(root, "_ensure_constant_baselines"):
                with self.assertRaisesRegex(RegistrationError, "Clean baseline unavailable"):
                    root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [2])

    def test_empty_baseline_mapping_is_valid(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertEqual(root._clean_constant_baseline or {}, {})

    def test_clean_start_rollback_restores_policy_and_pending_marker(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("items", [1], copy=False)
            root.snapshot_constants()
            root.set_constant_value("items", [2], copy=True)
            root._pending_shared_constant_accesses.add("items")
            with patch.object(
                root, "_rebuild_visible_state", side_effect=RuntimeError("commit failed")
            ):
                with self.assertRaisesRegex(RuntimeError, "commit failed"):
                    root.run_all(clean_start=True)
            self.assertEqual(root.get_constant_value("items"), [2])
            self.assertTrue(root._constant_copy_policies["items"])
            self.assertEqual(root._pending_shared_constant_accesses, {"items"})

    def test_copy_policy_and_pending_marker_metadata_are_validated(self) -> None:
        invalid_cases = [
            {"constant_copy_policies": {"items": "yes"}},
            {"constant_copy_policies": {"missing": False}},
            {
                "constant_copy_policies": {"items": True},
                "pending_shared_constant_accesses": ["items"],
            },
            {
                "constant_copy_policies": {"items": False},
                "pending_shared_constant_accesses": ["missing"],
            },
        ]
        for index, updates in enumerate(invalid_cases):
            with self.subTest(index=index):
                with TemporaryDirectory() as tmp:
                    bundle, state_path, _ = self._saved_payload(Path(tmp))
                    payload = pickle.loads(state_path.read_bytes())
                    payload.update(updates)
                    state_path.write_bytes(
                        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                    )
                    with self.assertRaises(PersistenceError):
                        PipelineHolder.load_pipeline(
                            bundle, forced_deleting=True, trust_project=True
                        )
        with TemporaryDirectory() as tmp:
            bundle, state_path, _ = self._saved_payload(Path(tmp))
            payload = pickle.loads(state_path.read_bytes())
            payload["constant_copy_policies"] = {"items": False}
            payload["pending_shared_constant_accesses"] = ["items"]
            state_path.write_bytes(
                pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
            )
            loaded = PipelineHolder.load_pipeline(
                bundle, forced_deleting=True, trust_project=True
            )
            self.assertEqual(loaded._pending_shared_constant_accesses, {"items"})
            self.assertFalse(loaded._constant_copy_policies["items"])

    def test_runtime_snapshot_does_not_copy_large_constant(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            value = [1] * 1000
            root.set_constant_value("items", value, copy=False)
            snapshot = root._snapshot_runtime_state()
            self.assertIs(snapshot[3]["items"], value)
            self.assertIs(root.manual_values["items"], value)


class CleanBaselineChildIsolationTests(unittest.TestCase):
    def test_child_clean_run_ignores_unavailable_parent_baseline(self) -> None:
        with TemporaryDirectory() as tmp:
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("items", [1])
            child.add_block("count", 1).register_function(read_items, ["child_result"])
            child.snapshot_constants()
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.set_constant_value("uncopyable", Lock(), copy=False)
            root.add_child_pipeline(child, 1)
            root.run_all()
            self.assertIsNotNone(root._clean_baseline_error)
            child.set_constant_value("items", [9])
            child.run_all(clean_start=True)
            self.assertEqual(child.get_value("child_result"), 1)
            self.assertEqual(child.get_constant_value("items"), [1])
            self.assertIsNotNone(root._clean_baseline_error)
