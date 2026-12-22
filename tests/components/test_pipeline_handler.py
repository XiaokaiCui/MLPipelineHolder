from __future__ import annotations

import gc
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
import pickle
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import threading
from typing import Any, NoReturn
import unittest
from unittest.mock import MagicMock
from unittest.mock import patch
import warnings
import weakref

from mlpipelineholder import GateBlock as TopLevelGateBlock
from mlpipelineholder import ExecutionError, GateBlock, PersistenceError, PipelineHandler, RegistrationError, ResolutionError
from mlpipelineholder.persistence.artifacts.store import ArtifactStore
from mlpipelineholder.core.models import ArtifactRecord, RuntimeValueReference, TorchStateArtifactRecord
from mlpipelineholder.persistence.artifacts.serializers import choose_serializer


@dataclass
class DemoConfig:
    base: int
    factor: int = 2


@dataclass
class NestedInnerConfig:
    x: int


@dataclass
class NestedOuterConfig:
    inner: NestedInnerConfig
    scale: float = 1.0


def produce_seed(base: int) -> int:
    return base + 1


def multiply(seed: int, factor: int) -> int:
    return seed * factor


def branch_left(seed: int) -> int:
    return seed + 10


def branch_right(seed: int) -> int:
    return seed + 20


def branch_left_unannotated(seed: int):
    return seed + 10


def combine(left: int, right: int) -> int:
    return left + right


def save_text(seed: int) -> str:
    return f"value={seed}"


def memory_text(seed: int) -> str:
    return f"memory={seed}"


def boom_function() -> int:
    secret_value = 40 + 2
    raise ValueError("traceback boom")
    return secret_value


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def save_json(seed: int) -> dict[str, int]:
    return {"seed": seed, "double": seed * 2}


def save_array(seed: int):
    from importlib import import_module

    return import_module("numpy").array([seed, seed + 1, seed + 2])


def save_large_dataframe(seed: int):
    from importlib import import_module

    pd = import_module("pandas")
    return pd.DataFrame({"value": [seed] * 3_000_001})


def save_dask_dataframe(seed: int):
    from importlib import import_module

    pd = import_module("pandas")
    dd = import_module("dask.dataframe")
    df = pd.DataFrame({"value": [seed, seed + 1, seed + 2]})
    return dd.from_pandas(df, npartitions=2)


def save_single_partition_dask_dataframe(seed: int):
    from importlib import import_module

    pd = import_module("pandas")
    dd = import_module("dask.dataframe")
    df = pd.DataFrame({"value": [seed, seed + 1, seed + 2]})
    return dd.from_pandas(df, npartitions=1)


def save_many_partition_dask_dataframe(seed: int):
    from importlib import import_module

    pd = import_module("pandas")
    dd = import_module("dask.dataframe")
    df = pd.DataFrame({"value": range(seed, seed + 3_200)})
    return dd.from_pandas(df, npartitions=32)


def save_expandable_dask_dataframe(seed: int):
    from importlib import import_module

    pd = import_module("pandas")
    dd = import_module("dask.dataframe")
    df = pd.DataFrame({"value": range(seed, seed + 10_000)})
    return dd.from_pandas(df, npartitions=2)


def read_text(saved_blob: str) -> str:
    return saved_blob.upper()


def late_seed(seed: int) -> int:
    return seed + 100


def pair(seed: int) -> tuple[int, int]:
    return seed, seed + 1


def atom_outputs_with_ignored_slots(base: int) -> tuple[str, int, str, float]:
    return "unused-first", base, "unused-third", base / 2


def needs_missing(missing: int) -> int:
    return missing


def logger_step(seed: int, logger) -> int:
    logger.info(f"seed={seed}")
    logger.result(f"final-seed={seed}")
    return seed


def print_step(seed: int) -> int:
    print(f"printed-seed={seed}")
    return seed


def another_print_step(seed: int) -> int:
    print(f"another-printed-seed={seed}")
    return seed + 1


def interrupting_print_step(executed_thread_ids: list[int]) -> NoReturn:
    executed_thread_ids.append(threading.get_ident())
    print("interrupting-print-step")
    raise KeyboardInterrupt("stop single-function block")


def print_then_fail() -> int:
    print("printed-before-failure")
    raise ValueError("failure after print")


def stdout_capabilities() -> tuple[bool, str | None]:
    sys.stdout.writelines(["captured ", "line\n"])
    return sys.stdout.isatty(), sys.stdout.encoding


def debug_and_info_step(seed: int, logger) -> int:
    logger.debug(f"debug-seed={seed}")
    logger.info(f"info-seed={seed}")
    return seed


def verbose_step(seed: int, verbose: bool = True) -> int:
    return seed


def always_skip() -> bool:
    return False


def child_value(seed: int, base: int) -> int:
    return seed + base


def unique_child_output(seed: int) -> int:
    return seed * 10


def always_true() -> bool:
    return True


def always_false() -> bool:
    return False


def needs_seed_gate(seed: int) -> bool:
    return seed > 0


def local_variadic_sum(base: int, *extra_values: int, factor: int = 1, **extra_items: int) -> int:
    return (base + sum(extra_values) + sum(extra_items.values())) * factor


def parameter_named_variadic_sum(*values: int, **named: int) -> int:
    return sum(values) + sum(named.values())


def strict_target(output_df: str, target_col: str, **extra_kwargs: Any) -> str:
    return output_df


def strict_target_no_kwargs(output_df: str, target_col: str) -> str:
    return output_df


def produce_two() -> tuple[str, str]:
    return "beta-value", "max-error-weight-value"


def read_feather(df_path: str) -> str:
    return f"df:{df_path}"


def pre_process_etfs(etfs_df: str, **extra_kwargs: Any) -> str:
    return etfs_df


def consume_etfs_df(etfs_df: str) -> str:
    return etfs_df


def build_torch_model():
    from importlib import import_module

    torch = import_module("torch")
    return torch.nn.Linear(2, 1)


def build_torch_optimizer():
    from importlib import import_module

    torch = import_module("torch")
    model = torch.nn.Linear(2, 1)
    return torch.optim.SGD(model.parameters(), lr=0.1)


def build_torch_model_optimizer_pairs():
    from importlib import import_module

    torch = import_module("torch")
    me_model = torch.nn.Linear(2, 1)
    me_optimizer = torch.optim.SGD(me_model.parameters(), lr=0.1)
    predictor_model = torch.nn.Linear(3, 1)
    predictor_optimizer = torch.optim.Adam(predictor_model.parameters(), lr=0.01)
    return me_model, me_optimizer, predictor_model, predictor_optimizer


def build_unserializable_object():
    from threading import Lock

    return Lock()


def produce_json() -> dict[str, int]:
    return {"value": 1}


def mutate_object_payload(payload: dict[str, float]) -> float:
    payload["weight"] = 9.0
    return payload["weight"]


def mutate_two_constant_payloads(
    copied: dict[str, float], shared: dict[str, float]
) -> tuple[float, float]:
    copied["weight"] = 9.0
    shared["weight"] = 9.0
    return copied["weight"], shared["weight"]


def mutate_then_raise(payload: dict[str, list[int]]) -> int:
    payload["items"].append(2)
    raise RuntimeError("boom after mutation")


def alias_constant_arguments(first: list[int], second: list[int]) -> int:
    if first is not second:
        raise AssertionError("aliased arguments must share the invocation copy")
    first.append(9)
    return len(second)


def mutate_list_constant(payload: list[int]) -> int:
    payload.append(9)
    return len(payload)


def mutate_gate_constant(payload: list[int]) -> bool:
    payload.append(9)
    return True


class SharedReturnCopy:
    def __deepcopy__(self, memo: dict[int, Any]) -> "SharedReturnCopy":
        return self


class ToggleFailureCopy:
    fail_on_copy = False

    def __deepcopy__(self, memo: dict[int, Any]) -> "ToggleFailureCopy":
        if type(self).fail_on_copy:
            raise TypeError("execution copy disabled")
        return ToggleFailureCopy()


def mutate_tensor_constant(tensor: Any) -> float:
    tensor.add_(1)
    return float(tensor.item())


def optimize_study_constant(study: Any) -> int:
    study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
    return len(study.trials)


def produce_mixed_key_mapping() -> dict[int | str, str]:
    return {1: "integer", "1": "string"}


def produce_tuple():
    return (1, 2)


def produce_none():
    return None


def child_result_step(logger) -> str:
    logger.result("child-result-42")
    return "child-out"


def helper_args_join(*items: str) -> str:
    return "|".join(items)


def helper_kwargs_only(**named: str) -> str:
    return "|".join(named[key] for key in sorted(named))


class StaticMethodContainer:
    @staticmethod
    def static_times_two(x: int) -> int:
        return x * 2

    @classmethod
    def class_times_three(cls, x: int) -> int:
        return x * 3

    class Nested:
        @staticmethod
        def nested_plus_one(x: int) -> int:
            return x + 1


def original_calc(x: int) -> int:
    return x * 2


def new_calc(x: int) -> int:
    return x * 100


def new_calc_v2(x: int) -> int:
    return x * 1000


def downstream(result: int) -> int:
    return result + 1


def use_constant_input(x: Any) -> Any:
    return x


def use_stock_project_root(stock_project_root: str) -> str:
    return stock_project_root


def join_with_variadics(prefix: str, *parts: str, **named_parts: str) -> str:
    ordered = [prefix, *parts, *[named_parts[key] for key in sorted(named_parts)]]
    return "|".join(ordered)


def implicit_input(value: int) -> int:
    return value + 1


def mutate_disk_backed_input(shared: str) -> str:
    return shared + "!"


def combine_optional_value(base: int, optional_value: int | None) -> int:
    return base if optional_value is None else base + optional_value


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


class PipelineHandlerTests(unittest.TestCase):
    def test_pipeline_runs_full_and_partial_flow(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("demo", DemoConfig(base=3, factor=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            branch = pipeline.add_block("branch", 2)
            branch.register_function(branch_left, ["left"])
            branch.register_function(branch_right, ["right"])

            final = pipeline.add_block("final", 3)
            final.register_function(combine, ["total"])
            final.register_function(multiply, ["scaled_total"])

            run = pipeline.run_all()

            self.assertEqual(run.status, "success")
            self.assertEqual(pipeline.para_value_dict["seed"], 4)
            self.assertEqual(pipeline.para_value_dict["left"], 14)
            self.assertEqual(pipeline.para_value_dict["right"], 24)
            self.assertEqual(pipeline.para_value_dict["total"], 38)
            self.assertEqual(pipeline.para_value_dict["scaled_total"], 16)

            pipeline.run_block("setup", overrides={"base": 10})
            self.assertEqual(pipeline.para_value_dict["seed"], 11)
            self.assertNotIn("left", pipeline.para_value_dict)
            self.assertNotIn("total", pipeline.para_value_dict)

            pipeline.run_from("branch")
            self.assertEqual(pipeline.para_value_dict["left"], 21)
            self.assertEqual(pipeline.para_value_dict["right"], 31)
            self.assertEqual(pipeline.para_value_dict["total"], 52)

    def test_pipeline_can_use_implicit_temporary_project_root(self) -> None:
        pipeline = PipelineHandler("implicit-root", DemoConfig(base=3, factor=4))

        try:
            self.assertTrue(pipeline.project_root.exists())
            self.assertEqual(pipeline.project_root.name, pipeline.metadata_root.parent.name)
            self.assertTrue((pipeline.project_root / "metadata").exists())
        finally:
            if pipeline.project_root.exists():
                shutil.rmtree(pipeline.project_root)

    def test_pipeline_can_omit_configuration_and_local_folder_path(self) -> None:
        pipeline = PipelineHandler("implicit-root-empty")

        try:
            self.assertEqual(pipeline.config, {})
            self.assertTrue(pipeline.project_root.exists())
            self.assertTrue((pipeline.project_root / "metadata").exists())
        finally:
            if pipeline.project_root.exists():
                shutil.rmtree(pipeline.project_root)

    def test_pipeline_can_pass_only_local_folder_path_by_keyword(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_root = tmp_path / "keyword-only-root"
            pipeline = PipelineHandler(
                "keyword-root",
                local_folder_path=project_root,
            )

            self.assertEqual(pipeline.config, {})
            self.assertEqual(pipeline.project_root, project_root)

    def test_child_pipeline_with_implicit_temporary_root_relocates_under_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=3), None)
            original_root = child.project_root

            parent.add_child_pipeline(child, 1)

            self.assertFalse(original_root.exists())
            self.assertEqual(child.project_root, parent.project_root / "children" / "child")
            self.assertTrue(child.project_root.exists())

    def test_saving_temp_root_pipeline_to_explicit_path_overrides_project_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("temp-root", DemoConfig(base=2), None)
            original_root = pipeline.project_root
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            target_root = tmp_path / "materialized"
            pipeline.save_pipeline(target_root)

            self.assertEqual(pipeline.project_root, target_root)
            self.assertFalse(original_root.exists())
            loaded = PipelineHandler.load_pipeline(target_root, forced_deleting=True, trust_project=True)
            self.assertEqual(loaded.get_value("seed"), 3)

    def test_disk_artifact_is_saved_and_loaded_for_downstream_use(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("disk", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            disk_block = pipeline.add_block("disk_write", 2)
            disk_block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            consumer = pipeline.add_block("consumer", 3)
            consumer.register_function(read_text, ["upper_blob"])

            pipeline.run_all()

            artifact = pipeline.para_value_dict["saved_blob"]
            self.assertIsInstance(artifact, ArtifactRecord)
            self.assertTrue(Path(artifact.file_path).exists())
            self.assertEqual(pipeline.para_value_dict["upper_blob"], "VALUE=3")

    def test_project_can_be_saved_and_loaded(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            save_dir = tmp_path / "save_bundle"
            pipeline.save_project(save_dir)
            loaded = PipelineHandler.load_project(save_dir, forced_deleting=True, trust_project=True)

            self.assertEqual(loaded.registration_name, "persisted")
            self.assertEqual(loaded.para_value_dict["seed"], 6)
            self.assertEqual(list(loaded.blocks_by_name), ["setup"])

    def test_pipeline_logger_preserves_existing_file_on_create(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            metadata_root = tmp_path / "metadata"
            metadata_root.mkdir(parents=True, exist_ok=True)
            log_path = metadata_root / "pipeline.log"
            log_path.write_text("old log\n", encoding="utf-8")

            pipeline = PipelineHandler("preserved-log", DemoConfig(base=1), tmp_path)

            self.assertEqual(
                pipeline.logger.log_file_path.read_text(encoding="utf-8"),
                "old log\n",
            )

    def test_load_pipeline_preserves_existing_log_with_current_load_messages(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)

            log_path = save_dir / "metadata" / "pipeline.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("stale log\n", encoding="utf-8")

            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            log_text = loaded.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("stale log", log_text)
            self.assertIn("Pipeline project directory has been copied from backup path", log_text)
            self.assertIn("Pipeline has been loaded from the project root", log_text)

    def test_save_pipeline_does_not_export_log_by_default(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)

            self.assertFalse((save_dir / "exported.log").exists())

    def test_save_pipeline_can_export_log_when_requested(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            export_log = tmp_path / "exported.log"
            pipeline.save_pipeline(save_dir, save_log_to_file=export_log)

            self.assertTrue(export_log.exists())
            self.assertIn(" INFO ", export_log.read_text(encoding="utf-8"))

    def test_save_pipeline_persists_live_torch_model_as_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("torch-save", {}, tmp_path / "project")
            block = pipeline.add_block("model", 1)
            block.register_function(build_torch_model, ["model_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            loaded_value = loaded.get_value("model_obj")

            self.assertEqual(type(loaded.para_value_dict["model_obj"]).__name__, "ArtifactRecord")
            self.assertEqual(loaded_value.__class__.__name__, "Linear")

    def test_save_pipeline_warns_and_uses_reference_for_unserializable_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("ref-save", {}, tmp_path / "project")
            block = pipeline.add_block("weird", 1)
            block.register_function(build_unserializable_object, ["weird_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.save_pipeline(save_dir, verbose=True)
            loaded = PipelineHandler.load_pipeline(
                save_dir,
                forced_deleting=True,
                auto_resolve_placeholders=False,
                trust_project=True,
            )

            self.assertTrue(
                any("reference placeholder" in str(item.message) for item in caught)
            )
            with self.assertRaises(ResolutionError):
                loaded.get_value("weird_obj")

    def test_save_pipeline_persists_live_torch_optimizer_as_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("torch-save", {}, tmp_path / "project")
            block = pipeline.add_block("optimizer", 1)
            block.register_function(build_torch_optimizer, ["optimizer_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            loaded_value = loaded.get_value("optimizer_obj")

            self.assertIsInstance(loaded.para_value_dict["optimizer_obj"], TorchStateArtifactRecord)
            self.assertIsInstance(loaded_value, TorchStateArtifactRecord)

    def test_save_pipeline_keeps_optimizer_model_pairs_separate(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("torch-pairs", {}, tmp_path / "project")
            block = pipeline.add_block("pairs", 1)
            block.register_function(
                build_torch_model_optimizer_pairs,
                ["me_model", "me_optimizer", "predictor_model", "predictor_optimizer"],
            )
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            me_optimizer = loaded.get_value("me_optimizer")
            predictor_optimizer = loaded.get_value("predictor_optimizer")

            self.assertIsInstance(me_optimizer, TorchStateArtifactRecord)
            self.assertIsInstance(predictor_optimizer, TorchStateArtifactRecord)
            self.assertEqual(me_optimizer.metadata.get("linked_model_variable"), "me_model")
            self.assertEqual(
                predictor_optimizer.metadata.get("linked_model_variable"),
                "predictor_model",
            )

    def test_save_pipeline_default_silences_save_warnings(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("ref-save-silent", {}, tmp_path / "project")
            block = pipeline.add_block("weird", 1)
            block.register_function(build_unserializable_object, ["weird_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.save_pipeline(save_dir)

            self.assertFalse(
                any("reference placeholder" in str(item.message) for item in caught)
            )

    def test_save_pipeline_verbose_keeps_save_warnings(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("ref-save-verbose", {}, tmp_path / "project")
            block = pipeline.add_block("weird", 1)
            block.register_function(build_unserializable_object, ["weird_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.save_pipeline(save_dir, verbose=True)

            self.assertTrue(
                any("reference placeholder" in str(item.message) for item in caught)
            )

    def test_save_pipeline_verbose_false_keeps_non_save_warnings(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("keep-other-warnings", {}, tmp_path / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(build_unserializable_object, ["weird_obj"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                pipeline.save_pipeline(save_dir, verbose=False)

            # load_pipeline warnings are unrelated to save and must still appear.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            self.assertTrue(
                any("historical function snapshots" in str(item.message) for item in caught)
            )

    def test_save_pipeline_warns_when_optimizer_has_no_linked_model(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("torch-save", {}, tmp_path / "project")
            block = pipeline.add_block("optimizer", 1)
            block.register_function(build_torch_optimizer, ["me_optimizer"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.save_pipeline(save_dir, verbose=True)

            self.assertTrue(
                any("without a linked model artifact" in str(item.message) for item in caught)
            )

    def test_logger_uses_persistent_file_handle(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logging", DemoConfig(base=1), tmp_path)

            first_handle = pipeline.logger._file_handle
            pipeline.logger.info("first")
            second_handle = pipeline.logger._file_handle
            pipeline.logger.info("second")

            self.assertIsNotNone(first_handle)
            self.assertIs(first_handle, second_handle)

    def test_logger_disable_keeps_console_and_result_history_active(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("before-disable")
            pipeline.logger.disable_file_logging()

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                pipeline.logger.info("console-only")
                pipeline.logger.result("history-only")

            log_text = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("before-disable", log_text)
            self.assertNotIn("console-only", log_text)
            self.assertNotIn("history-only", log_text)
            self.assertIn("console-only", captured_stdout.getvalue())
            self.assertTrue(
                any("history-only" in line for line in pipeline.get_result_history())
            )

    def test_logger_enable_resumes_appending_to_existing_log(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("before-disable")
            pipeline.logger.disable_file_logging()
            pipeline.logger.disable_file_logging()
            pipeline.logger.enable_file_logging()
            pipeline.logger.enable_file_logging()

            pipeline.logger.info("after-enable")

            log_text = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("before-disable", log_text)
            self.assertIn("after-enable", log_text)

    def test_show_recent_logs_prints_latest_lines_from_root_log(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("first-message")
            pipeline.logger.info("second-message")
            pipeline.logger.info("third-message")

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(2)
            output = captured.getvalue()
            self.assertIn("second-message", output)
            self.assertIn("third-message", output)
            self.assertNotIn("first-message", output)

    def test_show_recent_logs_defaults_to_five_and_validates_count(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("only-message")

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs()
            self.assertIn("only-message", captured.getvalue())

            with self.assertRaisesRegex(ValueError, "lines"):
                pipeline.logger.show_recent_logs(0)

    def test_list_history_logs_returns_saved_snapshots_sorted(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("logging", DemoConfig(base=1), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline()
            pipeline.save_pipeline()

            snapshots = pipeline.logger.list_history_logs()
            self.assertEqual(len(snapshots), 2)
            names = [snapshot.name for snapshot in snapshots]
            self.assertEqual(names, sorted(names))
            for snapshot in snapshots:
                self.assertRegex(
                    snapshot.name,
                    r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.\d{3}(_\d+)?\.log$",
                )
                self.assertTrue(snapshot.is_file())
            self.assertTrue(project_dir.joinpath("history_logs").is_dir())

    def test_list_history_logs_empty_when_no_snapshots_exist(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            self.assertEqual(pipeline.logger.list_history_logs(), [])

    def test_show_history_log_prints_requested_line_range(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("logging", DemoConfig(base=1), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline()

            snapshot = pipeline.logger.list_history_logs()[0]
            all_lines = snapshot.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(all_lines), 3)

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, 0, 2)
            self.assertEqual(captured.getvalue().splitlines(), all_lines[:2])

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, 1)
            self.assertEqual(captured.getvalue().splitlines(), all_lines[1:])

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name)
            self.assertEqual(captured.getvalue().splitlines(), all_lines)

    def test_show_history_log_raises_for_missing_snapshot(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            with self.assertRaises(FileNotFoundError):
                pipeline.logger.show_history_log("does-not-exist.log")

    def test_show_recent_logs_filters_by_level_case_insensitive(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("info-1")
            pipeline.logger.error("error-1")
            pipeline.logger.info("info-2")
            pipeline.logger.result("result-1")
            pipeline.logger.error("error-2")

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(10, "error")
            output = captured.getvalue()
            self.assertIn("error-1", output)
            self.assertIn("error-2", output)
            self.assertNotIn("info-", output)
            self.assertNotIn("result-", output)

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(10, "RESULT")
            self.assertIn("result-1", captured.getvalue())
            self.assertNotIn("error-", captured.getvalue())
            self.assertNotIn("info-", captured.getvalue())

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(10, "Result")
            self.assertIn("result-1", captured.getvalue())

    def test_show_recent_logs_applies_limit_after_level_filter(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            pipeline.logger.info("info-1")
            pipeline.logger.error("error-1")
            pipeline.logger.info("info-2")
            pipeline.logger.error("error-2")
            pipeline.logger.info("info-3")
            pipeline.logger.error("error-3")

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(1, "ERROR")
            output = captured.getvalue()
            self.assertIn("error-3", output)
            self.assertNotIn("error-1", output)
            self.assertNotIn("error-2", output)

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_recent_logs(2, "ERROR")
            output = captured.getvalue()
            self.assertIn("error-2", output)
            self.assertIn("error-3", output)
            self.assertNotIn("error-1", output)

    def test_show_recent_logs_invalid_level_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("logging", DemoConfig(base=1), Path(temp_dir))
            with self.assertRaisesRegex(ValueError, "Unknown log level"):
                pipeline.logger.show_recent_logs(5, "TRACE")

    def test_show_history_log_filters_by_level_and_range(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("logging", DemoConfig(base=1), project_dir)
            history_root = project_dir / "history_logs"
            history_root.mkdir(parents=True, exist_ok=True)
            snapshot = history_root / "2026-08-18_10-00-00.000.log"
            snapshot.write_text(
                "\n".join(
                    [
                        "10:00:00.000 INFO alpha",
                        "10:00:01.000 ERROR beta",
                        "10:00:02.000 PRINT gamma",
                        "10:00:03.000 RESULT delta",
                        "10:00:04.000 INFO epsilon",
                    ]
                ),
                encoding="utf-8",
            )

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, log_level="error")
            self.assertEqual(
                captured.getvalue().splitlines(),
                ["10:00:01.000 ERROR beta"],
            )

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, log_level="Result")
            self.assertEqual(
                captured.getvalue().splitlines(),
                ["10:00:03.000 RESULT delta"],
            )

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, 0, 2, "INFO")
            self.assertEqual(
                captured.getvalue().splitlines(),
                ["10:00:00.000 INFO alpha"],
            )

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name, log_level="PRINT")
            self.assertEqual(
                captured.getvalue().splitlines(),
                ["10:00:02.000 PRINT gamma"],
            )

            captured = StringIO()
            with patch("sys.stdout", captured):
                pipeline.logger.show_history_log(snapshot.name)
            self.assertEqual(len(captured.getvalue().splitlines()), 5)

            with self.assertRaisesRegex(ValueError, "Unknown log level"):
                pipeline.logger.show_history_log(snapshot.name, log_level="TRACE")

    def test_garbage_collected_replaced_child_does_not_close_parent_logger(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=1), tmp_path / "parent")
            stale_child = PipelineHandler("child", DemoConfig(base=1), tmp_path / "stale")
            parent.add_child_pipeline(stale_child, 1)
            self.assertIs(stale_child.logger, parent.logger)

            replacement = PipelineHandler(
                "child",
                DemoConfig(base=1),
                tmp_path / "replacement",
            )
            parent.add_child_pipeline(replacement, 1, forced=True)
            stale_child_reference = weakref.ref(stale_child)
            del stale_child
            gc.collect()

            self.assertIsNone(stale_child_reference())
            parent.logger.info("parent-after-stale-child-gc")
            self.assertIn(
                "parent-after-stale-child-gc",
                parent.logger.log_file_path.read_text(encoding="utf-8"),
            )

    def test_logger_disables_file_logging_after_oserror(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logging", DemoConfig(base=1), tmp_path)
            file_handle = pipeline.logger._file_handle
            self.assertIsNotNone(file_handle)
            if file_handle is None:
                self.fail("logger file handle should exist")
            file_handle.close()
            pipeline.logger._file_handle = MagicMock()
            pipeline.logger._file_handle.write.side_effect = OSError(24, "Too many open files")
            pipeline.logger._file_handle.flush.side_effect = OSError(24, "Too many open files")

            pipeline.logger.info("still logs to console")

            self.assertFalse(pipeline.logger._file_logging_enabled)

    def test_logger_flush_keeps_log_export_working(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            pipeline.logger.info("before export")

            export_log = tmp_path / "exported.log"
            pipeline.save_pipeline(save_log_to_file=export_log)

            self.assertIn("before export", export_log.read_text(encoding="utf-8"))

    def test_log_exception_writes_stdlib_traceback_to_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])

            with self.assertRaises(ExecutionError):
                pipeline.run_all()

            log_text = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("Failed run_all with run_id=", log_text)
            self.assertIn("Traceback (most recent call last)", log_text)
            self.assertIn("boom_function", log_text)
            self.assertIn("ValueError: traceback boom", log_text)
            self.assertNotIn("\x1b[", log_text)

    def test_log_exception_console_uses_uncoloured_rich_by_default(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                with self.assertRaises(ExecutionError):
                    pipeline.run_all()

            console_out = captured_stdout.getvalue()
            self.assertNotIn("\x1b[", console_out)
            self.assertTrue("╭" in console_out or "│" in console_out)

    def test_log_exception_console_uses_colourful_rich_when_enabled(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "traceback",
                DemoConfig(base=1),
                tmp_path,
                colourful_logs=True,
            )
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                with self.assertRaises(ExecutionError):
                    pipeline.run_all()

            self.assertIn("\x1b[", captured_stdout.getvalue())

    def test_nested_atom_failure_logs_one_outer_traceback(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("score_analysis_pipeline", {}, tmp_path)
            pipeline.create_atom_child_pipeline(
                "score_produce_median_params",
                10,
                needs_missing,
                output_variable_names="score_median_params",
                param_mapping={"missing": "score_best_params"},
            )

            with self.assertRaisesRegex(
                ResolutionError,
                "Cannot resolve argument 'score_best_params'",
            ):
                pipeline.run_block("score_produce_median_params")

            atom = pipeline.get_child_pipeline("score_produce_median_params")
            log_text = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertEqual(log_text.count("ERROR Failed run_block:"), 1)
            self.assertNotIn("ERROR Failed run_child:", log_text)
            self.assertEqual(
                log_text.count(
                    "ResolutionError: Cannot resolve argument 'score_best_params'"
                ),
                1,
            )
            self.assertEqual(pipeline.run_history[-1].status, "failed")
            self.assertEqual(atom.run_history[-1].status, "failed")

    def test_set_traceback_writing_disables_and_reenables_file_traceback(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])
            pipeline.logger.set_traceback_writing(False)

            with self.assertRaises(ExecutionError):
                pipeline.run_all()
            log_off = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("Failed run_all with run_id=", log_off)
            self.assertNotIn("Traceback (most recent call last)", log_off)

            pipeline.logger.set_traceback_writing()
            with self.assertRaises(ExecutionError):
                pipeline.run_all()
            log_on = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("Traceback (most recent call last)", log_on)

    def test_set_traceback_console_render_falls_back_to_plain(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])
            pipeline.logger.set_traceback_console_render(False)

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                with self.assertRaises(ExecutionError):
                    pipeline.run_all()

            console_out = captured_stdout.getvalue()
            self.assertIn("Traceback (most recent call last)", console_out)
            self.assertNotIn("╭", console_out)
            self.assertNotIn("│", console_out)

    def test_show_traceback_locals_toggles_locals_panel(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])
            pipeline.logger.set_show_traceback_locals(True)

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                with self.assertRaises(ExecutionError):
                    pipeline.run_all()
            self.assertIn("secret_value = 42", strip_ansi(captured_stdout.getvalue()))

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("failing", 1)
            block.register_function(boom_function, ["out"])

            captured_stdout = StringIO()
            with patch("mlpipelineholder.presentation.logger.sys_stdout", captured_stdout):
                with self.assertRaises(ExecutionError):
                    pipeline.run_all()
            self.assertNotIn("secret_value = 42", strip_ansi(captured_stdout.getvalue()))

    def test_traceback_settings_defaults_and_setters(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path)
            self.assertEqual(
                pipeline.logger.get_traceback_settings(),
                {
                    "log_traceback_to_file": True,
                    "show_traceback_locals": False,
                    "use_rich_traceback_console": True,
                },
            )

            pipeline.logger.set_traceback_writing(False)
            pipeline.logger.set_show_traceback_locals(True)
            pipeline.logger.set_traceback_console_render(False)
            self.assertEqual(
                pipeline.logger.get_traceback_settings(),
                {
                    "log_traceback_to_file": False,
                    "show_traceback_locals": True,
                    "use_rich_traceback_console": False,
                },
            )

    def test_traceback_settings_persist_through_save_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "traceback-flags",
                DemoConfig(base=1),
                tmp_path / "project",
                log_traceback_to_file=False,
                show_traceback_locals=True,
                use_rich_traceback_console=False,
            )
            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            self.assertEqual(
                loaded.logger.get_traceback_settings(),
                {
                    "log_traceback_to_file": False,
                    "show_traceback_locals": True,
                    "use_rich_traceback_console": False,
                },
            )

    def test_traceback_settings_legacy_payload_uses_defaults(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("traceback", DemoConfig(base=1), tmp_path / "project")
            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)

            payload_path = save_dir / "pipeline_state.pkl"
            import pickle

            with payload_path.open("rb") as handle:
                payload = pickle.load(handle)
            for key in ("log_traceback_to_file", "show_traceback_locals", "use_rich_traceback_console"):
                payload.pop(key, None)
            with payload_path.open("wb") as handle:
                pickle.dump(payload, handle)

            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            self.assertEqual(
                loaded.logger.get_traceback_settings(),
                {
                    "log_traceback_to_file": True,
                    "show_traceback_locals": False,
                    "use_rich_traceback_console": True,
                },
            )

    def test_duplicate_outputs_override_later_and_are_reported(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dup", DemoConfig(base=1), tmp_path)
            first = pipeline.add_block("first", 1)
            second = pipeline.add_block("second", 2)

            first.register_function(produce_seed, ["seed"])
            second.register_function(late_seed, ["seed"])
            pipeline.run_all()

            self.assertEqual(pipeline.get_value("seed"), 102)
            conflicts = pipeline.get_output_conflicts()
            self.assertEqual(conflicts["seed"]["created_by"], "dup/first")
            self.assertEqual(conflicts["seed"]["overridden_by"], ["dup/second"])

    def test_float_priority_branch_group_executes_first_matching_node_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("branching", {"pick_first": True, "base": 1, "factor": 2}, tmp_path)
            first = pipeline.add_block("first", 5.1)
            first.register_function(produce_seed, ["seed"])

            second_child = PipelineHandler("second_child", {"pick_first": False, "base": 100}, tmp_path / "child")
            second_child.set_gate_block("pick_first")
            child_block = second_child.add_block("child_block", 1.0)
            child_block.register_function(child_value, ["seed"])
            pipeline.add_child_pipeline(second_child, 5.3)

            final = pipeline.add_block("final", 6.0)
            final.register_function(multiply, ["scaled_total"])

            pipeline.run_all()

            self.assertEqual(pipeline.get_value("seed"), 2)
            self.assertEqual(pipeline.get_value("scaled_total"), 4)

    def test_get_priority_group_returns_group_names_and_active_node(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("branching", {"run_child": True, "base": 1}, tmp_path)
            first_child = PipelineHandler("child_a", {"base": 2}, tmp_path / "a")
            first_child.set_gate_block("run_child")
            first_child.add_block("child_block", 1.0)
            pipeline.add_child_pipeline(first_child, 5.1)

            second = pipeline.add_block("second", 5.2)
            second.register_function(produce_seed, ["seed"])

            names, active = pipeline.get_priority_group(5)

            self.assertEqual(names, ["child_a", "second"])
            self.assertEqual(active, "child_a")

    def test_get_priority_group_assumes_true_when_callable_gate_inputs_are_not_ready(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("branching", {"base": 1}, tmp_path)
            child = PipelineHandler("child_a", {"base": 2}, tmp_path / "a")
            child.set_gate_block(needs_seed_gate)
            child_block = child.add_block("child_block", 1.0)
            child_block.register_function(child_value, ["child_result"])
            pipeline.add_child_pipeline(child, 5.1)

            second = pipeline.add_block("second", 5.2)
            second.register_function(produce_seed, ["seed"])

            names, active = pipeline.get_priority_group(5)

            self.assertEqual(names, ["child_a", "second"])
            self.assertEqual(active, "child_a")

    def test_same_integer_priority_uses_next_node_when_first_child_gate_is_false(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("branching", {"run_child": False, "base": 1, "factor": 3}, tmp_path)
            first_child = PipelineHandler("child_a", {"base": 2}, tmp_path / "a")
            first_child.set_gate_block("run_child")
            child_block = first_child.add_block("child_block", 1.0)
            child_block.register_function(child_value, ["seed"])
            pipeline.add_child_pipeline(first_child, 5.1)

            second = pipeline.add_block("second", 5.2)
            second.register_function(produce_seed, ["seed"])
            final = pipeline.add_block("final", 6.0)
            final.register_function(multiply, ["scaled_total"])

            pipeline.run_all()

            self.assertEqual(pipeline.get_value("seed"), 2)
            self.assertEqual(pipeline.get_value("scaled_total"), 6)

    def test_chart_greys_child_pipeline_with_false_config_gate(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"run_child": False, "base": 1}, tmp_path / "parent")
            child = PipelineHandler("child", {"base": 2}, tmp_path / "child")
            child.set_gate_block("run_child")
            child_block = child.add_block("child_block", 1.0)
            child_block.register_function(child_value, ["child_result"])
            parent.add_child_pipeline(child, 5.1)

            chart = parent.describe_pipeline()

            self.assertRegex(chart, r"\x1b\[(3[1-6])m")

    def test_chart_greys_child_pipeline_when_config_misses_expected_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler(
                "parent", {"model_cls": "cls_b", "base": 1}, tmp_path / "parent"
            )
            child = PipelineHandler("child", {"base": 2}, tmp_path / "child")
            child.set_gate_block("model_cls", "cls_a")
            child_block = child.add_block("child_block", 1.0)
            child_block.register_function(child_value, ["child_result"])
            parent.add_child_pipeline(child, 5.1)

            chart = parent.describe_pipeline()

            self.assertRegex(chart, r"\x1b\[(3[1-6])m")
            self.assertRegex(chart, r"\x1b\[(37|97)m[├└│─ ]+")

    def test_replace_block_cleans_stale_producer_outputs_after_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("override", {"x": 10}, tmp / "project")
            block = pipeline.add_block("calc", 10.0)
            block.register_function(original_calc, ["result"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("result"), 20)
            save_dir = tmp / "bundle"
            pipeline.save_pipeline(save_dir)

            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            self.assertEqual(loaded.get_value("result"), 20)

            new_block = loaded.add_block("calc", 10.0, forced=True)
            new_block.register_function(new_calc, ["result"], forced=True)

            self.assertEqual(loaded.producer_outputs, {})
            with self.assertRaises(ResolutionError):
                loaded.get_value("result")

    def test_replace_block_prevents_downstream_stale_consumption(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("override-down", {"x": 10}, tmp / "project")
            calc = pipeline.add_block("calc", 10.0)
            calc.register_function(original_calc, ["result"])
            down = pipeline.add_block("down", 20.0)
            down.register_function(downstream, ["final"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("final"), 21)
            save_dir = tmp / "bundle"
            pipeline.save_pipeline(save_dir)

            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            new_calc = loaded.add_block("calc", 10.0, forced=True)
            new_calc.register_function(new_calc_v2, ["result"], forced=True)

            with self.assertRaises(ResolutionError):
                loaded.run_block("down")

    def test_overridden_disk_artifact_remains_available_by_producer(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("cleanup", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            first = pipeline.add_block("first", 2)
            first.register_function(save_text, ["shared"], save_to_disk=["shared"])
            second = pipeline.add_block("second", 3)
            second.register_function(memory_text, ["shared"])

            pipeline.run_all()

            artifact_dir = tmp_path / "artifacts"
            artifact_files = list(artifact_dir.rglob("*")) if artifact_dir.exists() else []
            self.assertEqual(pipeline.get_value("shared"), "memory=3")
            self.assertTrue(any(path.is_file() for path in artifact_files))
            self.assertEqual(pipeline.get_node_output("first", "shared"), "value=3")
            self.assertEqual(pipeline.get_node_output("second", "shared"), "memory=3")

    def test_referenced_artifact_is_not_deleted_during_rebuild(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            setup = child.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = child.add_block("disk_write", 2)
            block.register_function(save_text, ["shared"], save_to_disk=["shared"])
            child.run_all()
            parent.add_child_pipeline(child, 1)

            artifact = child.para_value_dict["shared"]
            self.assertIsInstance(artifact, ArtifactRecord)
            artifact_path = Path(artifact.file_path)
            self.assertTrue(artifact_path.exists())

            parent._rebuild_visible_state(parent._incoming_parent_outputs())

            self.assertTrue(artifact_path.exists())

    def test_earlier_block_individual_run_does_not_see_later_override(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("stale", DemoConfig(base=1, factor=1), tmp_path)
            first = pipeline.add_block("first", 1)
            second = pipeline.add_block("second", 2)
            first.register_function(produce_seed, ["seed"])
            second.register_function(late_seed, ["seed"])
            pipeline.run_all()

            pipeline.run_block("first", overrides={"base": 10})

            self.assertEqual(pipeline.get_value("seed"), 11)

    def test_multiple_outputs_require_matching_return_arity(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("pair", DemoConfig(base=2), tmp_path)
            first = pipeline.add_block("first", 1)
            first.register_function(produce_seed, ["seed"])
            second = pipeline.add_block("second", 2)
            second.register_function(pair, ["first_value", "second_value"])

            pipeline.run_all()
            self.assertEqual(pipeline.para_value_dict["first_value"], 3)
            self.assertEqual(pipeline.para_value_dict["second_value"], 4)

    def test_multi_output_error_reports_returned_type_and_declared_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("shape-error", DemoConfig(base=2), tmp_path)
            first = pipeline.add_block("first", 1)
            first.register_function(produce_seed, ["seed"])
            second = pipeline.add_block("second", 2)
            second.register_function(branch_left_unannotated, ["left", "right"])

            with self.assertRaises(ExecutionError) as exc_info:
                pipeline.run_all()

            message = str(exc_info.exception)
            self.assertIn("branch_left_unannotated", message)
            self.assertIn("returned int", message)
            self.assertIn("['left', 'right']", message)

    def test_missing_argument_raises_resolution_error(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("missing", DemoConfig(base=1), tmp_path)
            block = pipeline.add_block("broken", 1)
            block.register_function(needs_missing, ["x"])

            with self.assertRaises(ResolutionError):
                pipeline.run_all()

    def test_duplicate_block_priority_is_rejected(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("priority", DemoConfig(base=1), tmp_path)
            first = pipeline.add_block("first", 1)
            with self.assertRaises(RegistrationError):
                pipeline.add_block("second", 1)

            self.assertIsNotNone(first)
            self.assertEqual(list(pipeline.nodes_by_name), ["first"])

    def test_duplicate_block_can_be_replaced_with_force(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("priority", DemoConfig(base=1), tmp_path)
            first = pipeline.add_block("first", 1)
            first.register_function(produce_seed, ["seed"])

            replacement = pipeline.add_block("first", 1, forced=True)
            replacement.register_function(branch_left, ["left"])

            self.assertEqual(list(pipeline.nodes_by_name), ["first"])
            self.assertIs(pipeline.nodes_by_name["first"], replacement)

    def test_different_block_name_same_priority_raises_even_with_force(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("priority", DemoConfig(base=1), tmp_path)
            pipeline.add_block("first", 1)

            with self.assertRaises(RegistrationError):
                pipeline.add_block("second", 1, forced=True)

    def test_gate_block_can_be_replaced_with_force(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", DemoConfig(base=1), tmp_path)
            first = pipeline.add_gate_block(always_true)
            second = pipeline.add_gate_block(always_skip)
            replacement = pipeline.add_gate_block(always_skip, forced=True)

            self.assertIsNotNone(first)
            self.assertIsNone(second)
            self.assertIsNotNone(replacement)
            gate_block = pipeline.gate_block
            self.assertIsNotNone(gate_block)
            if gate_block is None:
                self.fail("gate block should exist")
            self.assertEqual(gate_block.registration.function_name, "always_skip")

    def test_callable_gate_expected_value_round_trips(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", DemoConfig(base=1), tmp_path / "project")
            pipeline.set_gate_block(always_false, expected_value=False)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            run = loaded.run_all()

            self.assertEqual(run.status, "success")
            self.assertEqual(loaded.get_value("seed"), 2)

    def test_boolean_config_field_can_define_gate_block(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", {"run_enabled": False}, tmp_path)
            pipeline.add_gate_block("run_enabled")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            run = pipeline.run_all()

            self.assertEqual(run.status, "skipped")
            self.assertIsNone(pipeline.get_value("seed"))

    def test_config_gate_can_use_custom_expected_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", {"model_cls": "cls_b", "base": 1}, tmp_path)
            pipeline.add_gate_block("model_cls", "cls_a")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            run = pipeline.run_all()

            self.assertEqual(run.status, "skipped")
            self.assertIsNone(pipeline.get_value("seed"))

    def test_config_gate_custom_expected_value_runs_when_matched(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", {"model_cls": "cls_a", "base": 1}, tmp_path)
            pipeline.add_gate_block("model_cls", "cls_a")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            run = pipeline.run_all()

            self.assertEqual(run.status, "success")
            self.assertEqual(pipeline.get_value("seed"), 2)

    def test_boolean_config_gate_round_trips_with_new_api(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", {"run_enabled": False}, tmp_path / "project")
            pipeline.add_gate_block("run_enabled")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            run = loaded.run_all()

            self.assertEqual(run.status, "skipped")
            self.assertIsNone(loaded.get_value("seed"))

    def test_custom_expected_value_gate_round_trips(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "gate",
                {"model_cls": "cls_b", "base": 1},
                tmp_path / "project",
            )
            pipeline.add_gate_block("model_cls", "cls_a")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            run = loaded.run_all()

            self.assertEqual(run.status, "skipped")
            self.assertIsNone(loaded.get_value("seed"))

    def test_update_config_overrides_known_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", DemoConfig(base=1, factor=2), tmp_path)
            pipeline.update_configs({"factor": 9})

            self.assertEqual(getattr(pipeline.config, "factor"), 9)

    def test_none_configuration_is_treated_as_empty(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", None, tmp_path)

            pipeline.set_configs({"new_value": 9})

            self.assertEqual(pipeline.config, {"new_value": 9})

    def test_dynamic_dataclass_config_field_is_visible_through_get_full_config(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", DemoConfig(base=1, factor=2), tmp_path)

            pipeline.set_configs({"selected_close_col": "Close"})

            self.assertEqual(pipeline.get_config_value("selected_close_col"), "Close")
            self.assertIn("selected_close_col", pipeline.get_full_config())

    def test_pipeline_rejects_unsafe_registration_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            for index, bad_name in enumerate((
                "",
                ".",
                "..",
                "a/b",
                "a\\b",
                "/absolute",
                "multi/part",
                "\x00nul",
                "D:relative",
                "name:stream",
                "name.",
                "name ",
                "CON",
                "nul.txt",
            )):
                with self.subTest(name=bad_name):
                    with self.assertRaises(RegistrationError):
                        PipelineHandler(
                            bad_name,
                            {},
                            Path(temp_dir) / f"case-{index}",
                        )

    def test_pipeline_accepts_safe_registration_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            for ok_name in ("simple", "with-hyphen", "with_underscore", "with.dot"):
                with self.subTest(name=ok_name):
                    pipeline = PipelineHandler(ok_name, {}, Path(temp_dir) / ok_name)
                    self.assertEqual(pipeline.registration_name, ok_name)

    def test_add_block_rejects_unsafe_registration_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("ok", {}, Path(temp_dir) / "ok")
            for bad_name in ("", ".", "..", "a/b", "a\\b", "/absolute", "\x00nul"):
                with self.subTest(name=bad_name):
                    with self.assertRaises(RegistrationError):
                        pipeline.add_block(bad_name, 1)

    def test_add_child_pipeline_rejects_unsafe_override_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = PipelineHandler("parent", {}, tmp / "parent")
            child = PipelineHandler("child", {}, tmp / "child")

            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 1, registration_name="../../evil")

            self.assertEqual(child.registration_name, "child")

    def test_load_pipeline_rejects_payload_with_unsafe_registration_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("safe", DemoConfig(base=2), tmp / "project")
            setup = pipeline.add_block("setup", 1)
            assert setup is not None
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline(tmp / "bundle")

            state_path = tmp / "bundle" / "pipeline_state.pkl"
            with state_path.open("rb") as handle:
                payload = pickle.load(handle)
            payload["registration_name"] = ".."
            with state_path.open("wb") as handle:
                pickle.dump(payload, handle)

            with self.assertRaises(PersistenceError):
                PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)

    def test_load_pipeline_rejects_saved_negative_execution_priority(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("neg-load", DemoConfig(base=2), tmp / "project")
            setup = pipeline.add_block("setup", 1)
            assert setup is not None
            setup.register_function(produce_seed, ["seed"])
            pipeline.save_pipeline(tmp / "bundle")

            state_path = tmp / "bundle" / "pipeline_state.pkl"
            with state_path.open("rb") as handle:
                payload = pickle.load(handle)
            payload["nodes"][0]["execution_priority"] = -1
            with state_path.open("wb") as handle:
                pickle.dump(payload, handle)

            with self.assertRaises(PersistenceError):
                PipelineHandler.load_pipeline(
                    tmp / "bundle",
                    forced_deleting=True,
                    trust_project=True,
                )

    def test_pipeline_creation_warns_and_reuses_non_empty_root_when_cleanup_cancelled(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            marker = tmp_path / "marker.txt"
            marker.write_text("occupied", encoding="utf-8")

            with patch("builtins.input", return_value="no"):
                with self.assertWarnsRegex(
                    UserWarning,
                    "clean_directory=True.*deletion was cancelled",
                ):
                    pipeline = PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        tmp_path,
                        clean_directory=True,
                    )

            self.assertEqual(marker.read_text(encoding="utf-8"), "occupied")
            self.assertEqual(pipeline.project_root, tmp_path)

    def test_pipeline_creation_cleans_non_empty_root_after_yes(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            (tmp_path / "marker.txt").write_text("occupied", encoding="utf-8")

            with patch("builtins.input", return_value="yes"):
                pipeline = PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    tmp_path,
                    clean_directory=True,
                )

            self.assertTrue(pipeline.project_root.exists())
            self.assertFalse((tmp_path / "marker.txt").exists())

    def test_pipeline_creation_cleans_root_and_backup_after_one_confirmation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_root = tmp_path / "project"
            backup_root = tmp_path / "backup"
            project_root.mkdir()
            backup_root.mkdir()
            (project_root / "project-marker.txt").write_text("project", encoding="utf-8")
            (backup_root / "backup-marker.txt").write_text("backup", encoding="utf-8")

            with patch("builtins.input", return_value="yes") as prompt:
                pipeline = PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    project_root,
                    pipeline_backup_directory=backup_root,
                    clean_directory=True,
                )

            prompt.assert_called_once()
            prompt_text = prompt.call_args.args[0]
            self.assertIn(str(project_root), prompt_text)
            self.assertIn(str(backup_root), prompt_text)
            self.assertTrue(pipeline.project_root.exists())
            self.assertFalse((project_root / "project-marker.txt").exists())
            self.assertFalse(backup_root.exists())

    def test_pipeline_creation_preserves_root_and_backup_when_joint_cleanup_cancelled(
        self,
    ) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_root = tmp_path / "project"
            backup_root = tmp_path / "backup"
            project_root.mkdir()
            backup_root.mkdir()
            project_marker = project_root / "project-marker.txt"
            backup_marker = backup_root / "backup-marker.txt"
            project_marker.write_text("project", encoding="utf-8")
            backup_marker.write_text("backup", encoding="utf-8")

            with patch("builtins.input", return_value="no") as prompt:
                with self.assertWarnsRegex(
                    UserWarning,
                    "pipeline root.*pipeline backup directory.*deletion was cancelled",
                ):
                    PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        project_root,
                        pipeline_backup_directory=backup_root,
                        clean_directory=True,
                    )

            prompt.assert_called_once()
            prompt_text = prompt.call_args.args[0]
            self.assertIn(str(project_root), prompt_text)
            self.assertIn(str(backup_root), prompt_text)
            self.assertEqual(project_marker.read_text(encoding="utf-8"), "project")
            self.assertEqual(backup_marker.read_text(encoding="utf-8"), "backup")

    def test_pipeline_creation_warns_and_reuses_root_when_confirmation_unavailable(
        self,
    ) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            marker = tmp_path / "marker.txt"
            marker.write_text("occupied", encoding="utf-8")

            with patch("builtins.input", side_effect=EOFError):
                with self.assertWarnsRegex(
                    UserWarning,
                    "interactive confirmation is unavailable",
                ):
                    pipeline = PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        tmp_path,
                        clean_directory=True,
                    )

            self.assertEqual(marker.read_text(encoding="utf-8"), "occupied")
            self.assertEqual(pipeline.project_root, tmp_path)

    def test_pipeline_creation_preserves_root_and_backup_when_confirmation_unavailable(
        self,
    ) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_root = tmp_path / "project"
            backup_root = tmp_path / "backup"
            project_root.mkdir()
            backup_root.mkdir()
            project_marker = project_root / "project-marker.txt"
            backup_marker = backup_root / "backup-marker.txt"
            project_marker.write_text("project", encoding="utf-8")
            backup_marker.write_text("backup", encoding="utf-8")

            with patch("builtins.input", side_effect=OSError):
                with self.assertWarnsRegex(
                    UserWarning,
                    "interactive confirmation is unavailable",
                ):
                    pipeline = PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        project_root,
                        pipeline_backup_directory=backup_root,
                        clean_directory=True,
                    )

            self.assertEqual(project_marker.read_text(encoding="utf-8"), "project")
            self.assertEqual(backup_marker.read_text(encoding="utf-8"), "backup")
            self.assertEqual(pipeline.project_root, project_root)
            self.assertEqual(pipeline.pipeline_backup_root, backup_root)

    def test_pipeline_creation_handles_closed_or_missing_stdin(self) -> None:
        closed_stdin = StringIO("")
        closed_stdin.close()
        for label, stdin in (("closed", closed_stdin), ("missing", None)):
            with self.subTest(stdin=label), TemporaryDirectory() as temp_dir:
                project_root = Path(temp_dir)
                marker = project_root / "marker.txt"
                marker.write_text("occupied", encoding="utf-8")

                with patch.object(sys, "stdin", stdin):
                    with self.assertWarnsRegex(
                        UserWarning,
                        "interactive confirmation is unavailable",
                    ):
                        pipeline = PipelineHandler(
                            "root-check",
                            DemoConfig(base=1),
                            project_root,
                            clean_directory=True,
                        )

                self.assertEqual(marker.read_text(encoding="utf-8"), "occupied")
                self.assertEqual(pipeline.project_root, project_root)

    def test_pipeline_creation_cleans_non_empty_root_after_short_yes(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            (tmp_path / "marker.txt").write_text("occupied", encoding="utf-8")

            with patch("builtins.input", return_value="y"):
                pipeline = PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    tmp_path,
                    clean_directory=True,
                )

            self.assertTrue(pipeline.project_root.exists())
            self.assertFalse((tmp_path / "marker.txt").exists())

    def test_pipeline_creation_prompts_when_only_backup_requires_cleanup(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_root = tmp_path / "project"
            backup_root = tmp_path / "backup"
            project_root.mkdir()
            backup_root.mkdir()
            (backup_root / "backup-marker.txt").write_text("backup", encoding="utf-8")

            with patch("builtins.input", return_value="yes") as prompt:
                PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    project_root,
                    pipeline_backup_directory=backup_root,
                    clean_directory=True,
                )

            prompt.assert_called_once()
            prompt_text = prompt.call_args.args[0]
            self.assertIn(str(project_root), prompt_text)
            self.assertIn(str(backup_root), prompt_text)
            self.assertTrue(project_root.exists())
            self.assertFalse(backup_root.exists())

    def test_pipeline_creation_does_not_prompt_for_empty_root_cleanup(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)

            with patch("builtins.input") as prompt:
                pipeline = PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    tmp_path,
                    clean_directory=True,
                )

            prompt.assert_not_called()
            self.assertEqual(pipeline.project_root, tmp_path)

    def test_pipeline_creation_repeats_cleanup_confirmation_each_time(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            (tmp_path / "marker.txt").write_text("occupied", encoding="utf-8")

            with patch("builtins.input", return_value="no") as prompt:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        tmp_path,
                        clean_directory=True,
                    )
                    PipelineHandler(
                        "root-check",
                        DemoConfig(base=1),
                        tmp_path,
                        clean_directory=True,
                    )

            self.assertEqual(prompt.call_count, 2)

    def test_pipeline_creation_validates_before_directory_cleanup(self) -> None:
        with TemporaryDirectory() as temp_dir:
            from types import SimpleNamespace

            tmp_path = Path(temp_dir)
            marker = tmp_path / "marker.txt"
            marker.write_text("occupied", encoding="utf-8")

            with patch("builtins.input") as prompt:
                with self.assertRaises(RegistrationError):
                    PipelineHandler(
                        "root-check",
                        SimpleNamespace(value=1),
                        tmp_path,
                        clean_directory=True,
                    )

            prompt.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "occupied")

    def test_pipeline_creation_refuses_to_clean_filesystem_root(self) -> None:
        filesystem_root = Path(Path.cwd().anchor)

        with patch("builtins.input") as prompt:
            with self.assertRaisesRegex(
                RegistrationError,
                "Refusing to clean filesystem root",
            ):
                PipelineHandler(
                    "root-check",
                    DemoConfig(base=1),
                    filesystem_root,
                    clean_directory=True,
                )

        prompt.assert_not_called()

    def test_get_full_config_includes_nested_parent_chain(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            grandparent = PipelineHandler(
                "grandparent", {"shared": "grand", "grand": 1}, tmp_path / "grandparent"
            )
            parent = PipelineHandler("parent", {"shared": "parent", "parent": 2}, tmp_path / "parent")
            child = PipelineHandler("child", {"shared": "child", "child": 3}, tmp_path / "child")

            grandparent.add_child_pipeline(parent, 1)
            parent.add_child_pipeline(child, 1)

            self.assertEqual(
                child.get_full_config(),
                {"shared": "child", "grand": 1, "parent": 2, "child": 3},
            )

    def test_get_config_value_prefers_child_over_parents(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            grandparent = PipelineHandler(
                "grandparent", {"shared": "grand", "grand": 1}, tmp_path / "grandparent"
            )
            parent = PipelineHandler("parent", {"shared": "parent", "parent": 2}, tmp_path / "parent")
            child = PipelineHandler("child", {"shared": "child", "child": 3}, tmp_path / "child")

            grandparent.add_child_pipeline(parent, 1)
            parent.add_child_pipeline(child, 1)

            self.assertEqual(child.get_config_value("shared"), "child")
            self.assertEqual(child.get_config_value("parent"), 2)
            self.assertEqual(child.get_config_value("grand"), 1)

    def test_get_config_value_raises_for_missing_key(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", {"present": 1}, tmp_path)

            with self.assertRaises(ResolutionError):
                pipeline.get_config_value("missing")

    def test_save_pipeline_defaults_to_project_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("save-default", DemoConfig(base=4), tmp_path)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            saved_path = pipeline.save_pipeline()

            self.assertEqual(saved_path, tmp_path)
            self.assertTrue((tmp_path / "pipeline_state.pkl").exists())

    def test_update_config_skips_names_conflicting_with_declared_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", DemoConfig(base=1, factor=2), tmp_path)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            pipeline.set_configs({"seed": 99})

            self.assertFalse(hasattr(pipeline.config, "seed"))

    def test_set_config_allows_new_non_conflicting_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", DemoConfig(base=1, factor=2), tmp_path)

            pipeline.set_configs({"missing": 9})

            self.assertEqual(getattr(pipeline.config, "missing"), 9)

    def test_update_config_rejects_new_non_existing_fields(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("config", DemoConfig(base=1, factor=2), tmp_path)

            with self.assertRaises(ResolutionError):
                pipeline.update_configs({"missing": 9})

    def test_get_value_loads_disk_backed_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            disk_block = pipeline.add_block("disk_write", 2)
            disk_block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()

            self.assertEqual(pipeline.get_value("saved_blob"), "value=3")

    def test_update_value_updates_visible_pipeline_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            pipeline.update_value("seed", 99)

            self.assertEqual(pipeline.get_value("seed"), 99)

    def test_update_value_updates_latest_producer_state(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            pipeline.update_value("seed", 42)
            pipeline._rebuild_visible_state()

            self.assertEqual(pipeline.get_value("seed"), 42)

    def test_update_value_failed_serialization_keeps_previous_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("tx-update", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("b", 2)
            block.register_function(save_json, ["blob"], save_to_disk=["blob"])
            pipeline.run_all()

            old_record = pipeline.para_value_dict["blob"]
            old_path = Path(old_record.file_path)
            self.assertTrue(old_path.exists())

            with self.assertRaises(PersistenceError):
                pipeline.update_value("blob", build_unserializable_object())

            self.assertTrue(old_path.exists())
            self.assertEqual(pipeline.get_value("blob"), {"seed": 3, "double": 6})

    def test_update_value_reusing_same_record_keeps_artifact_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("tx-reuse", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("b", 2)
            block.register_function(save_json, ["blob"], save_to_disk=["blob"])
            pipeline.run_all()

            record = pipeline.para_value_dict["blob"]
            record_path = Path(record.file_path)

            pipeline.update_value("blob", record)

            self.assertTrue(record_path.exists())
            self.assertEqual(pipeline.get_value("blob"), {"seed": 3, "double": 6})

    def test_update_value_success_removes_previous_artifact_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("tx-commit", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("b", 2)
            block.register_function(save_json, ["blob"], save_to_disk=["blob"])
            pipeline.run_all()

            old_path = Path(pipeline.para_value_dict["blob"].file_path)
            self.assertTrue(old_path.exists())

            pipeline.update_value("blob", {"current": 9})

            self.assertFalse(old_path.exists())
            self.assertEqual(pipeline.get_value("blob"), {"current": 9})

    def test_set_constant_value_failed_serialization_keeps_previous_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("tx-const", {}, tmp_path)
            pipeline.set_constant_value("big", {"a": 1}, to_disk=True)

            old_record = pipeline.manual_values["big"]
            old_path = Path(old_record.file_path)
            self.assertTrue(old_path.exists())

            with self.assertRaises(PersistenceError):
                pipeline.set_constant_value(
                    "big", build_unserializable_object(), to_disk=True
                )

            self.assertTrue(old_path.exists())
            self.assertEqual(pipeline.get_constant_value("big"), {"a": 1})

    def test_update_value_rejects_unknown_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            with self.assertRaises(ResolutionError):
                pipeline.update_value("missing", 1)

    def test_set_constant_value_creates_new_pipeline_owned_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            pipeline.set_constant_value("manual_value", 123)

            self.assertEqual(pipeline.get_constant_value("manual_value"), 123)

    def test_pipeline_rejects_builtin_name_in_configuration(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)

            with self.assertRaises(RegistrationError):
                PipelineHandler("values", {"list": 1}, tmp_path)

    def test_set_constant_value_rejects_builtin_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.set_constant_value("id", 123)

    def test_define_expression_runtime_rejects_non_import_statements(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("runtime", DemoConfig(base=2), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.define_expression_runtime("value = 1")

    def test_define_expression_runtime_rejects_wildcard_imports(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("runtime", DemoConfig(base=2), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.define_expression_runtime("from math import *")

    def test_define_expression_runtime_rejects_relative_imports(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("runtime", DemoConfig(base=2), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.define_expression_runtime("from .module import helper")

    def test_define_expression_runtime_allows_indented_multiline_imports(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("runtime", DemoConfig(base=2), tmp_path)

            pipeline.define_expression_runtime(
                """
                    import math
                    from functools import partial
                """
            )

            self.assertEqual(
                pipeline.get_expression_runtime_code(),
                "import math\nfrom functools import partial",
            )

    def test_set_value_updates_existing_value_via_update_semantics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            pipeline.set_value("seed", 77)

            self.assertEqual(pipeline.get_value("seed"), 77)

    def test_get_value_rejects_pipeline_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            pipeline.set_constant_value("manual_value", 123)

            with self.assertRaises(ResolutionError):
                pipeline.get_value("manual_value")

    def test_update_value_rejects_pipeline_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            pipeline.set_constant_value("manual_value", 123)

            with self.assertRaises(ResolutionError):
                pipeline.update_value("manual_value", 9)

    def test_set_value_rejects_pipeline_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            pipeline.set_constant_value("manual_value", 123)

            with self.assertRaises(ResolutionError):
                pipeline.set_value("manual_value", 9)

    def test_get_constant_value_rejects_unknown_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            with self.assertRaises(ResolutionError):
                pipeline.get_constant_value("missing")

    def test_set_constant_value_rejects_declared_output_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            with self.assertRaises(RegistrationError):
                pipeline.set_constant_value("seed", 5)

    def test_set_constant_value_rejects_produced_value_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            with self.assertRaises(RegistrationError):
                pipeline.set_constant_value("seed", 5)

    def test_set_constant_value_rejects_grandchild_declared_output_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            middle = PipelineHandler("middle", DemoConfig(base=2), tmp_path / "middle")
            leaf = PipelineHandler("leaf", DemoConfig(base=2), tmp_path / "leaf")
            leaf_block = leaf.add_block("setup", 1)
            leaf_block.register_function(produce_seed, ["seed"])
            middle.add_child_pipeline(leaf, 10)
            root.add_child_pipeline(middle, 10)

            with self.assertRaises(RegistrationError):
                root.set_constant_value("seed", 5)

    def test_set_constant_value_allows_sibling_only_output_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            sibling_a = PipelineHandler("sibling_a", DemoConfig(base=2), tmp_path / "a")
            sibling_a_block = sibling_a.add_block("setup", 1)
            sibling_a_block.register_function(produce_seed, ["seed"])
            sibling_b = PipelineHandler("sibling_b", DemoConfig(base=2), tmp_path / "b")
            root.add_child_pipeline(sibling_a, 10)
            root.add_child_pipeline(sibling_b, 20)
            root.run_all()

            sibling_b.set_constant_value("seed", 5)
            self.assertEqual(sibling_b.get_constant_value("seed"), 5)
            root.snapshot_constants()
            root.run_all(clean_start=True)
            self.assertEqual(sibling_b.get_constant_value("seed"), 5)

    def test_register_function_skips_output_conflicting_with_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            pipeline.set_constant_value("seed", 5)

            setup = pipeline.add_block("setup", 1)
            registration = setup.register_function(produce_seed, ["seed"])

            self.assertIsNone(registration)
            self.assertEqual(len(setup.functions), 0)

    def test_add_child_pipeline_rejects_output_conflicting_with_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            root.set_constant_value("seed", 5)
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            child_block = child.add_block("setup", 1)
            child_block.register_function(produce_seed, ["seed"])

            with self.assertRaises(RegistrationError):
                root.add_child_pipeline(child, 10)

    def test_register_function_in_grandchild_skips_output_conflicting_with_root_constant(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            root.set_constant_value("seed", 5)
            middle = PipelineHandler("middle", DemoConfig(base=2), tmp_path / "middle")
            leaf = PipelineHandler("leaf", DemoConfig(base=2), tmp_path / "leaf")
            middle.add_child_pipeline(leaf, 10)
            root.add_child_pipeline(middle, 10)

            leaf_block = leaf.add_block("setup", 1)
            registration = leaf_block.register_function(produce_seed, ["seed"])

            self.assertIsNone(registration)
            self.assertEqual(len(leaf_block.functions), 0)

    def test_get_constant_value_nearest_wins_sibling_over_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            sibling_a = PipelineHandler("sibling_a", DemoConfig(base=2), tmp_path / "a")
            sibling_b = PipelineHandler("sibling_b", DemoConfig(base=2), tmp_path / "b")
            root.set_constant_value("shared", 1)
            sibling_a.set_constant_value("shared", 2)
            root.add_child_pipeline(sibling_a, 10)
            root.add_child_pipeline(sibling_b, 20)

            self.assertEqual(sibling_b.get_constant_value("shared"), 2)
            self.assertEqual(sibling_a.get_constant_value("shared"), 2)
            self.assertEqual(root.get_constant_value("shared"), 1)

    def test_get_constant_value_child_constant_overrides_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            root.set_constant_value("shared", 1)
            child.set_constant_value("shared", 2)
            root.add_child_pipeline(child, 10)

            self.assertEqual(child.get_constant_value("shared"), 2)

    def test_get_constant_value_grandchild_sees_middle_constant_over_grandparent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            middle = PipelineHandler("middle", DemoConfig(base=2), tmp_path / "middle")
            leaf = PipelineHandler("leaf", DemoConfig(base=2), tmp_path / "leaf")
            root.set_constant_value("shared", 1)
            middle.set_constant_value("shared", 2)
            root.add_child_pipeline(middle, 10)
            middle.add_child_pipeline(leaf, 10)

            self.assertEqual(leaf.get_constant_value("shared"), 2)

    def test_set_value_injects_declared_but_cleared_produced_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            pipeline.set_value("seed", 77)

            self.assertEqual(pipeline.get_value("seed"), 77)

    def test_set_value_rejects_unknown_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("values", DemoConfig(base=2), tmp_path)

            with self.assertRaises(ResolutionError):
                pipeline.set_value("missing", 1)

    def test_constant_artifact_record_round_trips_through_save_and_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            source = tmp_path / "source"
            pipeline = PipelineHandler("values", DemoConfig(base=2), source)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            disk_block = pipeline.add_block("disk_write", 2)
            disk_block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            record = pipeline.para_value_dict["saved_blob"]
            self.assertIsInstance(record, ArtifactRecord)

            pipeline.set_constant_value("blob_constant", record)
            pipeline.save_pipeline()

            backup = tmp_path / "backup"
            shutil.copytree(source, backup)

            with patch("builtins.input", side_effect=["yes", ""]):
                loaded = PipelineHandler.load_pipeline(backup, forced_deleting=True, trust_project=True)
            self.assertEqual(loaded.get_constant_value("blob_constant"), "value=3")
            self.assertEqual(loaded.get_value("saved_blob"), "value=3")

    def test_get_block_returns_registered_block(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("lookup", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)

            self.assertIs(pipeline.get_block("setup"), setup)

    def test_get_child_pipeline_returns_registered_child(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=3), tmp_path / "child")
            parent.add_child_pipeline(child, 1)

            self.assertIs(parent.get_child_pipeline("child"), child)

    def test_list_child_pipeline_names_returns_direct_children_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child_b = PipelineHandler("child_b", DemoConfig(base=3), tmp_path / "child-b")
            child_a = PipelineHandler("child_a", DemoConfig(base=4), tmp_path / "child-a")
            parent.add_child_pipeline(child_b, 2)
            parent.add_child_pipeline(child_a, 1)
            parent.add_block("local_block", 3)

            self.assertEqual(parent.list_child_pipeline_names(), ["child_a", "child_b"])

    def test_get_block_rejects_child_pipeline_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=3), tmp_path / "child")
            parent.add_child_pipeline(child, 1)

            with self.assertRaises(RegistrationError):
                parent.get_block("child")

    def test_get_child_pipeline_rejects_block_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("lookup", DemoConfig(base=2), tmp_path)
            pipeline.add_block("setup", 1)

            with self.assertRaises(RegistrationError):
                pipeline.get_child_pipeline("setup")

    def test_reset_gate_block_clears_existing_gate(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate", {"run_enabled": False, "base": 1}, tmp_path)
            pipeline.add_gate_block("run_enabled")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            pipeline.reset_gate_block()
            run = pipeline.run_all()

            self.assertEqual(run.status, "success")
            self.assertEqual(pipeline.get_value("seed"), 2)

    def test_json_artifact_uses_json_serializer(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("json", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("json_write", 2)
            block.register_function(save_json, ["json_blob"], save_to_disk=["json_blob"])
            pipeline.run_all()

            artifact = pipeline.para_value_dict["json_blob"]
            self.assertEqual(artifact.serializer, "json")
            self.assertEqual(pipeline.get_value("json_blob"), {"seed": 3, "double": 6})

    def test_json_serializer_excludes_tuple(self) -> None:
        self.assertNotEqual(choose_serializer((1, 2)), "json")

    def test_json_serializer_excludes_mixed_type_dict_keys(self) -> None:
        self.assertEqual(choose_serializer({1: "integer", "1": "string"}), "pickle")

    def test_json_serializer_excludes_non_string_dict_keys(self) -> None:
        self.assertEqual(choose_serializer({1: "value"}), "pickle")

    def test_json_serializer_excludes_set_and_non_finite_floats(self) -> None:
        self.assertEqual(choose_serializer({1, 2, 3}), "pickle")
        self.assertEqual(choose_serializer(float("nan")), "pickle")
        self.assertEqual(choose_serializer([float("inf")]), "pickle")

    def test_json_serializer_accepts_exact_json_safe_values(self) -> None:
        safe_value = {
            "name": "x",
            "count": 3,
            "ratio": 1.5,
            "ok": True,
            "none": None,
            "items": [1, "two", 3.0, None, False, ["nested"]],
        }
        self.assertEqual(choose_serializer(safe_value), "json")

    def test_tuple_disk_artifact_round_trips_preserving_type(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("tuple", {}, tmp_path)
            block = pipeline.add_block("tuple_write", 1)
            block.register_function(produce_tuple, ["pair_blob"], save_to_disk=["pair_blob"])
            pipeline.run_all()

            artifact = pipeline.para_value_dict["pair_blob"]
            self.assertEqual(artifact.serializer, "pickle")
            value = pipeline.get_value("pair_blob")
            self.assertIsInstance(value, tuple)
            self.assertEqual(value, (1, 2))

    def test_mixed_key_dict_disk_artifact_round_trips_without_entry_loss(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("mixed-keys", {}, tmp_path)
            block = pipeline.add_block("producer", 1)
            block.register_function(
                produce_mixed_key_mapping,
                ["mapping_blob"],
                save_to_disk=["mapping_blob"],
            )
            pipeline.run_all()

            artifact = pipeline.para_value_dict["mapping_blob"]
            self.assertEqual(artifact.serializer, "pickle")
            value = pipeline.get_value("mapping_blob")
            self.assertEqual(len(value), 2)
            self.assertEqual(value[1], "integer")
            self.assertEqual(value["1"], "string")

    def test_numpy_artifact_uses_numpy_serializer(self) -> None:
        from importlib import import_module

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("numpy", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("numpy_write", 2)
            block.register_function(save_array, ["array_blob"], save_to_disk=["array_blob"])
            pipeline.run_all()

            artifact = pipeline.para_value_dict["array_blob"]
            self.assertEqual(artifact.serializer, "numpy")
            np = import_module("numpy")
            np.testing.assert_array_equal(pipeline.get_value("array_blob"), np.array([3, 4, 5]))

    def test_large_pandas_dataframe_uses_parquet_serializer(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("parquet", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("parquet_write", 2)
            block.register_function(save_large_dataframe, ["large_df"], save_to_disk=["large_df"])
            pipeline.run_all()

            artifact = pipeline.para_value_dict["large_df"]
            self.assertEqual(artifact.serializer, "parquet")
            loaded = pipeline.get_value("large_df")
            self.assertEqual(loaded.__class__.__name__, "DataFrame")
            self.assertEqual(len(loaded), 3_000_001)
            self.assertTrue(Path(artifact.file_path).is_file())

    def test_dask_dataframe_uses_parquet_serializer(self) -> None:
        try:
            __import__("dask.dataframe")
        except Exception:
            self.skipTest("dask.dataframe is not available")

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dask-parquet", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("parquet_write", 2)
            block.register_function(save_dask_dataframe, ["dask_df"], save_to_disk=["dask_df"])
            pipeline.run_all()

            artifact = pipeline.para_value_dict["dask_df"]
            self.assertEqual(artifact.serializer, "parquet")
            loaded = pipeline.get_value("dask_df")
            self.assertEqual(loaded.__class__.__name__, "DataFrame")
            self.assertTrue(Path(artifact.file_path).is_dir())
            self.assertGreaterEqual(getattr(loaded, "npartitions", 0), 2)

    def test_dask_parquet_serializer_keeps_two_file_minimum(self) -> None:
        try:
            __import__("dask.dataframe")
        except ImportError:
            self.skipTest("dask.dataframe is not available")

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dask-minimum", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("parquet_write", 2)
            block.register_function(
                save_single_partition_dask_dataframe,
                ["dask_df"],
                save_to_disk=["dask_df"],
            )

            pipeline.run_all()

            artifact = pipeline.para_value_dict["dask_df"]
            parquet_files = list(Path(artifact.file_path).glob("*.parquet"))
            self.assertEqual(len(parquet_files), 2)

    def test_dask_parquet_serializer_coalesces_excessive_tiny_partitions(self) -> None:
        try:
            __import__("dask.dataframe")
        except ImportError:
            self.skipTest("dask.dataframe is not available")

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dask-coalesce", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("parquet_write", 2)
            block.register_function(
                save_many_partition_dask_dataframe,
                ["dask_df"],
                save_to_disk=["dask_df"],
            )

            pipeline.run_all()

            artifact = pipeline.para_value_dict["dask_df"]
            parquet_files = list(Path(artifact.file_path).glob("*.parquet"))
            self.assertEqual(len(parquet_files), 2)

    def test_atom_child_pipeline_is_atom_pipeline_subclass_after_load(self) -> None:
        from mlpipelineholder.execution.atom_pipeline import AtomPipeline
        from mlpipelineholder.pipeline_holder import PipelineHolder

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project = tmp_path / "project"
            pipeline = PipelineHandler("root", DemoConfig(base=2), project)
            pipeline.create_atom_child_pipeline(
                "atom",
                1,
                produce_seed,
                output_variable_names="seed",
            )
            atom = pipeline.get_child_pipeline("atom")
            self.assertIsInstance(atom, AtomPipeline)
            self.assertIsInstance(atom, PipelineHolder)
            self.assertTrue(atom._is_atom)

            pipeline.run_all()
            pipeline.save_pipeline()
            loaded = PipelineHandler.load_pipeline(project, forced_deleting=True, trust_project=True)
            loaded_atom = loaded.get_child_pipeline("atom")
            self.assertIsInstance(loaded_atom, AtomPipeline)
            self.assertTrue(loaded_atom._is_atom)
            self.assertEqual(loaded.get_value("seed"), pipeline.get_value("seed"))

    def test_dask_parquet_serializer_expands_large_partitions_automatically(self) -> None:
        try:
            __import__("dask.dataframe")
        except ImportError:
            self.skipTest("dask.dataframe is not available")

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dask-expand", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("parquet_write", 2)
            block.register_function(
                save_expandable_dask_dataframe,
                ["dask_df"],
                save_to_disk=["dask_df"],
            )

            with patch(
                "mlpipelineholder.integrations.dataframe._DASK_TARGET_PARTITION_SIZE",
                "1KiB",
            ):
                pipeline.run_all()

            artifact = pipeline.para_value_dict["dask_df"]
            parquet_files = list(Path(artifact.file_path).glob("*.parquet"))
            self.assertGreater(len(parquet_files), 2)

    def test_overridden_dask_parquet_artifact_remains_available_by_producer(self) -> None:
        try:
            __import__("dask.dataframe")
        except Exception:
            self.skipTest("dask.dataframe is not available")

        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("dask-delete", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            first = pipeline.add_block("first", 2)
            first.register_function(save_dask_dataframe, ["shared_df"], save_to_disk=["shared_df"])
            second = pipeline.add_block("second", 3)
            second.register_function(save_text, ["shared_df"])

            pipeline.run_all()

            artifact_dir = tmp_path / "artifacts"
            self.assertTrue(any(path.is_dir() for path in artifact_dir.rglob("*.parquet")))
            self.assertEqual(pipeline.get_value("shared_df"), "value=3")
            historical = pipeline.get_node_output("first", "shared_df")
            self.assertEqual(historical.compute()["value"].tolist(), [3, 4, 5])
            self.assertEqual(pipeline.get_node_output("second", "shared_df"), "value=3")

    def test_feather_artifact_preserves_range_index(self) -> None:
        from importlib import import_module

        pd = import_module("pandas")
        with TemporaryDirectory() as temp_dir:
            store = ArtifactStore(Path(temp_dir))
            frame = pd.DataFrame({"value": [1, 2, 3]}, index=pd.RangeIndex(5, 8))

            record = store.save("frame", frame, "block", "function", "run1")

            self.assertEqual(record.serializer, "feather")
            loaded = store.load(record)
            pd.testing.assert_frame_equal(frame, loaded, check_index_type=False)
            self.assertEqual(loaded.index.tolist(), [5, 6, 7])
            self.assertEqual(loaded.index.name, frame.index.name)

    def test_feather_artifact_preserves_datetime_index(self) -> None:
        from importlib import import_module

        pd = import_module("pandas")
        with TemporaryDirectory() as temp_dir:
            store = ArtifactStore(Path(temp_dir))
            frame = pd.DataFrame(
                {"value": [1.0, 2.0, 3.0]},
                index=pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"], name="date"),
            )

            record = store.save("frame", frame, "block", "function", "run1")

            self.assertEqual(record.serializer, "feather")
            loaded = store.load(record)
            pd.testing.assert_frame_equal(frame, loaded)

    def test_feather_artifact_preserves_string_index(self) -> None:
        from importlib import import_module

        pd = import_module("pandas")
        with TemporaryDirectory() as temp_dir:
            store = ArtifactStore(Path(temp_dir))
            frame = pd.DataFrame(
                {"value": [10, 20, 30]},
                index=pd.Index(["alpha", "beta", "gamma"], name="symbol"),
            )

            record = store.save("frame", frame, "block", "function", "run1")

            self.assertEqual(record.serializer, "feather")
            loaded = store.load(record)
            pd.testing.assert_frame_equal(frame, loaded)

    def test_feather_artifact_preserves_named_index(self) -> None:
        from importlib import import_module

        pd = import_module("pandas")
        with TemporaryDirectory() as temp_dir:
            store = ArtifactStore(Path(temp_dir))
            frame = pd.DataFrame({"value": [7, 8, 9]}, index=pd.Index([0, 1, 2], name="row_id"))

            record = store.save("frame", frame, "block", "function", "run1")

            self.assertEqual(record.serializer, "feather")
            loaded = store.load(record)
            pd.testing.assert_frame_equal(frame, loaded)

    def test_feather_artifact_preserves_multi_index(self) -> None:
        from importlib import import_module

        pd = import_module("pandas")
        with TemporaryDirectory() as temp_dir:
            store = ArtifactStore(Path(temp_dir))
            frame = pd.DataFrame(
                {"value": [100, 200, 300]},
                index=pd.MultiIndex.from_tuples(
                    [("a", 1), ("b", 2), ("c", 3)], names=["letter", "number"]
                ),
            )

            record = store.save("frame", frame, "block", "function", "run1")

            self.assertEqual(record.serializer, "feather")
            loaded = store.load(record)
            pd.testing.assert_frame_equal(frame, loaded)

    def test_describe_pipeline_contains_blocks_functions_and_io(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("describe", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            disk_block = pipeline.add_block("disk_write", 2)
            disk_block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            third = pipeline.add_block("third", 3)
            third.register_function(verbose_step, ["kept_seed"])

            chart = strip_ansi(pipeline.describe_pipeline())

            self.assertIn("PipelineHolder(describe)", chart)
            self.assertIn("[1] setup", chart)
            self.assertIn("produce_seed(base) -> seed", chart)
            self.assertIn("[2] disk_write", chart)
            self.assertIn("save_text(seed) -> saved_blob*", chart)
            self.assertIn("verbose_step(seed)", chart)
            self.assertNotIn("verbose_step(seed, verbose)", chart)
            self.assertNotIn("-> bool", chart)

    def test_chart_shows_block_scoped_args_and_kwargs_only_when_referenced(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "describe-helpers",
                {
                    "base_value": 1,
                    "factor_value": 2,
                    "arg_one": 3,
                    "arg_two": 4,
                    "kw_bonus": 5,
                },
                tmp_path,
            )
            block = pipeline.add_block("block", 1)
            block.register_args("args_a", ("arg_one", "arg_two"))
            block.register_kwargs("kwargs_a", {"bonus": "kw_bonus"})
            block.register_args("unused_args", ("arg_one",))
            block.register_function(
                local_variadic_sum,
                ["result"],
                param_mapping={"base": "base_value", "factor": "factor_value"},
                var_pos_name="args_a",
                var_kw_name="kwargs_a",
            )

            chart = strip_ansi(pipeline.describe_pipeline())

            self.assertIn("local_variadic_sum(base_value, factor_value, args_a, kwargs_a)", chart)
            self.assertNotIn("unused_args", chart)

    def test_chart_shows_upstream_dependency_for_parameter_named_variadics(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "describe-implicit-helpers",
                {"base": 1, "bonus": 5},
                tmp_path / "pipeline",
            )
            source = pipeline.add_block("source", 1)
            source.register_function(produce_seed, ["first"])
            block = pipeline.add_block("build", 2)
            block.register_args("values", ["first"])
            block.register_kwargs("named", {"bonus": "bonus"})
            block.register_function(parameter_named_variadic_sum, ["total"])

            chart = strip_ansi(pipeline.describe_pipeline())

            self.assertIn(
                "parameter_named_variadic_sum(first, bonus)",
                chart,
            )

    def test_str_and_repr_show_pipeline_chart(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("describe", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            self.assertEqual(strip_ansi(str(pipeline)), strip_ansi(pipeline.describe_pipeline()))
            self.assertEqual(strip_ansi(repr(pipeline)), strip_ansi(pipeline.describe_pipeline()))

    def test_logger_is_injected_and_result_history_is_recorded(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logger", DemoConfig(base=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            logging_block = pipeline.add_block("logging", 2)
            logging_block.register_function(logger_step, ["logged_seed"])
            pipeline.run_all()

            history = pipeline.get_result_history()
            self.assertEqual(len(history), 1)
            self.assertIn(" RESULT final-seed=5", history[0])
            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn(" INFO seed=5", log_text)
            self.assertIn(" RESULT final-seed=5", log_text)

    def test_print_result_history_writes_result_entries(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logger", DemoConfig(base=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            logging_block = pipeline.add_block("logging", 2)
            logging_block.register_function(logger_step, ["logged_seed"])
            pipeline.run_all()

            output = StringIO()
            with patch("sys.stdout", output):
                pipeline.print_result_history()

            self.assertIn(" RESULT final-seed=5", output.getvalue())

    def test_clear_result_history_keeps_disk_log(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logger", DemoConfig(base=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            logging_block = pipeline.add_block("logging", 2)
            logging_block.register_function(logger_step, ["logged_seed"])
            pipeline.run_all()

            log_text_before = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            pipeline.clear_result_history()

            self.assertEqual(pipeline.get_result_history(), [])
            log_text_after = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertEqual(log_text_before, log_text_after)

    def test_print_output_is_tee_logged_by_default(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("print", DemoConfig(base=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            printer = pipeline.add_block("printer", 2)
            printer.register_function(print_step, ["printed_seed"])

            output = StringIO()
            with patch("sys.stdout", output):
                pipeline.run_all()

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("printed-seed=5", output.getvalue())
            self.assertIn(" PRINT printed-seed=5", log_text)

    def test_print_output_can_be_logger_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("print", DemoConfig(base=4), tmp_path)
            pipeline.set_print_capture_mode("logger_only")
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            printer = pipeline.add_block("printer", 2)
            printer.register_function(print_step, ["printed_seed"])

            output = StringIO()
            with patch("sys.stdout", output):
                pipeline.run_all()

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertNotIn("printed-seed=5", output.getvalue())
            self.assertIn(" PRINT printed-seed=5", log_text)

    def test_single_function_print_capture_restores_stdout_after_keyboard_interrupt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("print", {}, tmp_path)
            interrupting_block = pipeline.add_block("interrupting", 1)
            interrupting_block.register_function(interrupting_print_step, ["never_written"])
            executed_thread_ids: list[int] = []
            pipeline.set_constant_value(
                "executed_thread_ids", executed_thread_ids, copy=False
            )
            caller_thread_id = threading.get_ident()

            # Given: a patched stdout and a single-function block that prints then interrupts.
            output = StringIO()

            # When: the block runs under print capture.
            with patch("sys.stdout", output):
                self.assertIs(sys.stdout, output)
                with self.assertRaises(KeyboardInterrupt):
                    pipeline.run_block("interrupting")

                # Then: patched stdout remains active for the caller after cleanup.
                self.assertIs(sys.stdout, output)

            # Then: execution should have happened on the caller thread.
            self.assertEqual(executed_thread_ids, [caller_thread_id])

    def test_parallel_block_prints_are_not_redirect_logged(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("print", DemoConfig(base=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            printer = pipeline.add_block("printer", 2)
            printer.register_function(print_step, ["printed_seed"])
            printer.register_function(another_print_step, ["printed_seed_2"])

            output = StringIO()
            with patch("sys.stdout", output):
                pipeline.run_all()

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("printed-seed=5", output.getvalue())
            self.assertIn("another-printed-seed=5", output.getvalue())
            self.assertNotIn(" PRINT printed-seed=5", log_text)
            self.assertNotIn(" PRINT another-printed-seed=5", log_text)

    def test_set_log_level_filters_debug_but_keeps_info(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logging", DemoConfig(base=4), tmp_path)
            pipeline.set_log_level("info")
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            logging_block = pipeline.add_block("logging", 2)
            logging_block.register_function(debug_and_info_step, ["logged_seed"])

            pipeline.run_all()

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn(" DEBUG debug-seed=5", log_text)
            self.assertIn(" INFO info-seed=5", log_text)

    def test_set_log_level_rejects_unknown_level(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("logging", DemoConfig(base=4), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.set_log_level("nope")

    def test_save_project_defaults_to_project_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("save-default", DemoConfig(base=4), tmp_path)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                saved_path = pipeline.save_project(verbose=True)

            self.assertEqual(saved_path, tmp_path)
            self.assertTrue((tmp_path / "pipeline_state.pkl").exists())
            self.assertTrue(
                any("historical function behavior" in str(item.message) for item in caught)
            )

    def test_grandchild_project_root_rebases_under_grandparent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            grandparent = PipelineHandler("grandparent", DemoConfig(base=1), tmp_path / "grandparent")
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            grandchild = PipelineHandler("grandchild", DemoConfig(base=3), tmp_path / "grandchild")

            child_block = grandchild.add_block("work", 1)
            child_block.register_function(produce_seed, ["seed"])
            parent.add_child_pipeline(grandchild, 1)
            grandparent.add_child_pipeline(parent, 1, forced=True)

            expected_root = (
                grandparent.project_root / "children" / "parent" / "children" / "grandchild"
            )
            self.assertEqual(grandchild.project_root, expected_root)
            self.assertEqual(grandchild.metadata_root, expected_root / "metadata")

    def test_child_attachment_removes_old_root_after_move(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=1), tmp_path / "parent")
            child_root = tmp_path / "child"
            child_root.mkdir(parents=True, exist_ok=True)
            (child_root / "marker.txt").write_text("moved", encoding="utf-8")
            child = PipelineHandler("child", DemoConfig(base=2), child_root)

            parent.add_child_pipeline(child, 1)

            self.assertFalse(child_root.exists())
            self.assertTrue((parent.project_root / "children" / "child").exists())

    def test_load_project_emits_function_preservation_warning(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            project_dir = tmp_path / "project"
            pipeline = PipelineHandler("persisted", DemoConfig(base=5), project_dir)
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            save_dir = tmp_path / "save_bundle"
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                pipeline.save_project(save_dir, verbose=True)

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                PipelineHandler.load_project(save_dir, forced_deleting=True, trust_project=True)

            self.assertTrue(
                any("historical function snapshots" in str(item.message) for item in caught)
            )

    def test_attached_child_reads_historical_result_lines_from_current_log_format(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=4), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=4), tmp_path / "child")
            setup = child.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            logging_block = child.add_block("logging", 2)
            logging_block.register_function(logger_step, ["logged_seed"])
            child.run_all()

            parent.add_child_pipeline(child, 1)

            history = child.get_result_history()
            self.assertTrue(any(" RESULT final-seed=5" in line for line in history))

    def test_loaded_child_pipeline_uses_restored_nested_project_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=5), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=5), tmp_path / "child")
            block = child.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            parent.add_child_pipeline(child, 1)

            save_dir = tmp_path / "bundle"
            parent.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            loaded_child = loaded.get_child_pipeline("child")

            self.assertEqual(
                loaded_child.project_root,
                tmp_path / "parent" / "children" / "child",
            )

    def test_nested_pipeline_with_gate_round_trips_through_save_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            setup = parent.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("child", DemoConfig(base=50, factor=1), tmp_path / "child")
            child.set_gate_block(always_skip)
            child_block = child.add_block("child_unique", 1)
            child_block.register_function(unique_child_output, ["child_only"])
            parent.add_child_pipeline(child, 2)
            parent.run_all()

            save_dir = tmp_path / "bundle"
            parent.save_project(save_dir)
            loaded = PipelineHandler.load_project(save_dir, forced_deleting=True, trust_project=True)
            loaded.run_all()

            self.assertEqual(loaded.get_value("seed"), 4)
            self.assertIsNone(loaded.get_value("child_only"))

    def test_remove_block_invalidates_removed_and_downstream_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("remove", DemoConfig(base=3, factor=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            branch = pipeline.add_block("branch", 2)
            branch.register_function(branch_left, ["left"])
            final = pipeline.add_block("final", 3)
            final.register_function(multiply, ["scaled_total"])
            pipeline.run_all()

            pipeline.remove_block("branch")

            self.assertNotIn("branch", pipeline.blocks_by_name)
            self.assertNotIn("left", pipeline.para_value_dict)
            self.assertNotIn("scaled_total", pipeline.para_value_dict)
            self.assertIn("seed", pipeline.para_value_dict)

    def test_child_pipeline_can_use_parent_outputs_and_own_config(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            parent_setup = parent.add_block("setup", 1)
            parent_setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("child", DemoConfig(base=100, factor=1), tmp_path / "child")
            child_block = child.add_block("child_block", 1)
            child_block.register_function(child_value, ["child_result"])

            parent.add_child_pipeline(child, 2)
            parent.run_all()

            self.assertEqual(parent.get_value("child_result"), 104)
            self.assertEqual(child.get_value("child_result"), 104)

    def test_grandchild_pipeline_can_use_root_config_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler(
                "root",
                {"stock_project_root": "/tmp/stocks", "base": 1},
                tmp_path / "root",
            )
            parent = PipelineHandler("parent", {"base": 2}, tmp_path / "parent")
            grandchild = PipelineHandler("grandchild", {"base": 3}, tmp_path / "grandchild")

            grandchild_block = grandchild.add_block("read_root_config", 1.0)
            grandchild_block.register_function(use_stock_project_root, ["resolved_root"])
            parent.add_child_pipeline(grandchild, 1.0)
            root.add_child_pipeline(parent, 1.0, forced=True)

            root.run_all()

            self.assertEqual(root.get_value("resolved_root"), "/tmp/stocks")
            self.assertEqual(parent.get_value("resolved_root"), "/tmp/stocks")
            self.assertEqual(grandchild.get_value("resolved_root"), "/tmp/stocks")

    def test_ancestor_get_value_can_read_descendant_output(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=1), tmp_path / "root")
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            grandchild = PipelineHandler("grandchild", DemoConfig(base=3), tmp_path / "grandchild")

            block = grandchild.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            grandchild.run_all()
            parent.add_child_pipeline(grandchild, 1)
            root.add_child_pipeline(parent, 1, forced=True)

            self.assertEqual(root.get_value("seed"), 4)

    def test_child_gate_can_resolve_parent_config_field(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"run_child": False, "base": 3, "factor": 4}, tmp_path / "parent")
            parent_setup = parent.add_block("setup", 1)
            parent_setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("child", DemoConfig(base=100, factor=1), tmp_path / "child")
            child.set_gate_block("run_child")
            child_block = child.add_block("child_unique", 1)
            child_block.register_function(unique_child_output, ["child_only"])

            parent.add_child_pipeline(child, 2)
            parent.run_all()

            self.assertIsNone(parent.get_value("child_only"))

    def test_gate_block_skip_keeps_existing_parent_value_and_sets_unique_child_output_none(
        self,
    ) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            parent_setup = parent.add_block("setup", 1)
            parent_setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("child", DemoConfig(base=50, factor=1), tmp_path / "child")
            child.set_gate_block(always_skip)
            child_block = child.add_block("child_block", 1)
            child_block.register_function(child_value, ["seed"])
            child_unique = child.add_block("child_unique", 2)
            child_unique.register_function(unique_child_output, ["child_only"])

            parent.add_child_pipeline(child, 2)
            parent.run_all()

            self.assertEqual(parent.get_value("seed"), 4)
            self.assertIsNone(parent.get_value("child_only"))

    def test_child_pipeline_priority_conflict_is_rejected_only_at_parent_level(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            parent.add_block("setup", 1)
            child = PipelineHandler("child", DemoConfig(base=10, factor=1), tmp_path / "child")
            child.add_block("internal", 1)

            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 1)

            self.assertIsNone(child.parent_pipeline)
            self.assertEqual(child.project_root, tmp_path / "child")

    def test_child_pipeline_can_be_replaced_with_force(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            first_child = PipelineHandler("child", DemoConfig(base=10, factor=1), tmp_path / "child-a")
            first_block = first_child.add_block("first", 1)
            first_block.register_function(child_value, ["child_result"])
            parent.add_child_pipeline(first_child, 2)

            second_child = PipelineHandler("child", DemoConfig(base=20, factor=1), tmp_path / "child-b")
            second_block = second_child.add_block("second", 1)
            second_block.register_function(unique_child_output, ["child_only"])
            replacement = parent.add_child_pipeline(second_child, 2, forced=True)

            self.assertIsNotNone(replacement)
            self.assertIs(parent.nodes_by_name["child"], second_child)

    def test_add_child_pipeline_rejects_name_matching_ancestor_pipeline(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("shared_name", DemoConfig(base=1), tmp_path / "root")
            child = PipelineHandler("shared_name", DemoConfig(base=2), tmp_path / "child")

            with self.assertRaises(RegistrationError):
                root.add_child_pipeline(child, 1)

    def test_add_child_pipeline_rejects_duplicate_descendant_pipeline_name_in_related_tree(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=1), tmp_path / "root")

            first_parent = PipelineHandler("first_parent", DemoConfig(base=1), tmp_path / "first-parent")
            first_grandchild = PipelineHandler("shared_descendant", DemoConfig(base=1), tmp_path / "first-grandchild")
            first_parent.add_child_pipeline(first_grandchild, 1)
            root.add_child_pipeline(first_parent, 1)

            second_parent = PipelineHandler("second_parent", DemoConfig(base=1), tmp_path / "second-parent")
            second_grandchild = PipelineHandler("shared_descendant", DemoConfig(base=1), tmp_path / "second-grandchild")
            second_parent.add_child_pipeline(second_grandchild, 1)

            with self.assertRaises(RegistrationError):
                root.add_child_pipeline(second_parent, 2)

    def test_forced_add_child_pipeline_reparents_from_old_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            first_parent = PipelineHandler("first", DemoConfig(base=1), tmp_path / "first")
            second_parent = PipelineHandler("second", DemoConfig(base=1), tmp_path / "second")
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            block = child.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            first_parent.add_child_pipeline(child, 1)
            second_parent.add_child_pipeline(child, 1, forced=True)

            self.assertNotIn("child", first_parent.nodes_by_name)
            self.assertIs(second_parent.get_child_pipeline("child"), child)
            self.assertIs(child.parent_pipeline, second_parent)

    def test_attaching_pre_run_child_exposes_existing_outputs_to_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=1), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            block = child.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])

            child.run_all()
            parent.add_child_pipeline(child, 1)

            self.assertEqual(parent.get_value("seed"), 3)

    def test_child_inherits_memory_profile_setting_from_parent(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler(
                "parent",
                DemoConfig(base=1),
                tmp_path / "parent",
                memory_profile_logging=True,
            )
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")

            parent.add_child_pipeline(child, 1)

            self.assertTrue(child.memory_profile_logging)

    def test_grandchildren_inherit_memory_flags_when_subtree_attached(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler(
                "root",
                DemoConfig(base=1),
                tmp_path / "root",
                memory_profile_logging=True,
                memory_saving_mode=True,
            )
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=3), tmp_path / "child")
            parent.add_child_pipeline(child, 1)

            root.add_child_pipeline(parent, 1, forced=True)

            self.assertTrue(parent.memory_profile_logging)
            self.assertTrue(parent.memory_saving_mode)
            self.assertTrue(child.memory_profile_logging)
            self.assertTrue(child.memory_saving_mode)

    def test_memory_flags_round_trip_through_save_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "memory-flags",
                DemoConfig(base=1),
                tmp_path / "project",
                memory_saving_mode=True,
                memory_profile_logging=True,
            )
            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            self.assertTrue(loaded.memory_saving_mode)
            self.assertTrue(loaded.memory_profile_logging)

    def test_memory_saving_mode_preserves_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "memory",
                DemoConfig(base=2, factor=4),
                tmp_path,
                memory_saving_mode=True,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            branch = pipeline.add_block("branch", 2)
            branch.register_function(branch_left, ["left"])
            final = pipeline.add_block("final", 3)
            final.register_function(multiply, ["scaled_total"])

            pipeline.run_all()

            self.assertIn("left", pipeline.para_value_dict)
            self.assertIn("scaled_total", pipeline.para_value_dict)

    def test_memory_saving_cleanup_releases_native_allocator_pools(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "memory-native",
                DemoConfig(base=2, factor=4),
                tmp_path,
                memory_saving_mode=True,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            with patch(
                "mlpipelineholder.pipeline_holder._release_native_allocators"
            ) as release:
                pipeline.run_all()

            release.assert_called()

    def test_memory_profile_logging_reports_all_cleanup_phases(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "memory-log",
                DemoConfig(base=2, factor=4),
                tmp_path,
                memory_saving_mode=True,
                memory_profile_logging=True,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            pipeline.run_all()

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("memory after_compute setup", log_text)
            self.assertIn("memory after_cleanup setup", log_text)

    def test_memory_profile_logging_skips_duplicate_child_wrapper_lines(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler(
                "parent",
                DemoConfig(base=2, factor=4),
                tmp_path / "parent",
                memory_saving_mode=True,
                memory_profile_logging=True,
            )
            child = PipelineHandler("child", DemoConfig(base=2, factor=4), tmp_path / "child")
            block = child.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            parent.add_child_pipeline(child, 1)

            parent.run_all()

            log_text = (tmp_path / "parent" / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("memory after_compute setup", log_text)
            self.assertIn("memory after_cleanup setup", log_text)
            self.assertNotIn("memory after_compute child", log_text)
            self.assertNotIn("memory after_cleanup child", log_text)

    def test_memory_saving_mode_false_keeps_old_behavior(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "memory-off",
                DemoConfig(base=2, factor=4),
                tmp_path,
                memory_saving_mode=False,
                memory_profile_logging=False,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            branch = pipeline.add_block("branch", 2)
            branch.register_function(branch_left, ["left"])
            final = pipeline.add_block("final", 3)
            final.register_function(multiply, ["scaled_total"])

            pipeline.run_all()

            self.assertIn("left", pipeline.para_value_dict)
            self.assertIn("scaled_total", pipeline.para_value_dict)
            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertNotIn("memory after_compute", log_text)
            self.assertNotIn("memory after_cleanup", log_text)

    def test_save_load_parent_with_pre_run_children_preserves_children_and_visibility(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=1), tmp_path / "parent")

            child_one = PipelineHandler("pipeline_children_1", DemoConfig(base=2), tmp_path / "child1")
            child_one_block = child_one.add_block("setup", 1)
            child_one_block.register_function(produce_seed, ["seed"])
            child_one.run_all()

            child_two = PipelineHandler("pipeline_children_2", DemoConfig(base=3), tmp_path / "child2")
            child_two_block = child_two.add_block("copy", 1)
            child_two_block.register_function(branch_left, ["left"])

            parent.add_child_pipeline(child_one, 10, forced=True)
            parent.add_child_pipeline(child_two, 20, forced=True)

            save_dir = tmp_path / "bundle"
            parent.save_pipeline(save_dir)
            loaded_parent = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)

            loaded_child_one = loaded_parent.get_child_pipeline("pipeline_children_1")
            loaded_child_two = loaded_parent.get_child_pipeline("pipeline_children_2")

            self.assertEqual(loaded_child_one.get_value("seed"), 3)
            self.assertEqual(loaded_parent.get_value("seed"), 3)
            self.assertEqual(loaded_child_two.get_value("seed"), 3)

    def test_load_pipeline_from_copied_tree_restores_canonical_work_tree(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            source = tmp_path / "source"
            pipeline = PipelineHandler("source", DemoConfig(base=2), source)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("disk_write", 2)
            block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            pipeline.save_pipeline()

            copied = tmp_path / "copied"
            shutil.copytree(source, copied)

            with patch("builtins.input", side_effect=["no", "yes"]) as mocked_input:
                loaded = PipelineHandler.load_pipeline(copied, trust_project=True)
            artifact = loaded.para_value_dict["saved_blob"]

            self.assertEqual(mocked_input.call_count, 2)
            self.assertIsInstance(artifact, ArtifactRecord)
            self.assertTrue(str(artifact.file_path).startswith(str(source)))
            self.assertEqual(loaded.pipeline_backup_root, copied)
            self.assertEqual(loaded.get_value("saved_blob"), "value=3")

    def test_load_pipeline_from_copied_tree_can_adopt_new_project_root(self) -> None:
        with TemporaryDirectory() as temp_dir:
            # Given a copied pipeline tree with an attached child artifact
            tmp_path = Path(temp_dir)
            source = tmp_path / "source"
            parent = PipelineHandler("source", DemoConfig(base=2), source)
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            block = child.add_block("disk_write", 1)
            if block is None:
                raise AssertionError("add_block should return a block")
            block.register_function(
                produce_seed,
                ["saved_blob"],
                save_to_disk=["saved_blob"],
            )
            parent.add_child_pipeline(child, 1)
            parent.run_all()
            parent.save_pipeline()
            copied = tmp_path / "copied"
            shutil.copytree(source, copied)
            new_backup = tmp_path / "new_backup"

            # When the user adopts the loading path and supplies a backup path
            with patch(
                "builtins.input",
                side_effect=["yes", str(new_backup)],
            ) as mocked_input:
                loaded = PipelineHandler.load_pipeline(copied, forced_deleting=True, trust_project=True)

            # Then the root and descendant paths move to the copy
            loaded_child = loaded.get_child_pipeline("child")
            artifact = loaded_child.para_value_dict["saved_blob"]
            self.assertEqual(mocked_input.call_count, 2)
            self.assertEqual(loaded.project_root, copied)
            self.assertEqual(loaded.pipeline_backup_root, new_backup)
            self.assertEqual(loaded_child.project_root, copied / "children" / "child")
            self.assertIsInstance(artifact, ArtifactRecord)
            self.assertTrue(str(artifact.file_path).startswith(str(loaded_child.project_root)))
            self.assertEqual(loaded.get_value("saved_blob"), 3)

    def test_load_pipeline_from_copied_tree_can_clear_backup_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            # Given a manually copied pipeline tree
            tmp_path = Path(temp_dir)
            source = tmp_path / "source"
            pipeline = PipelineHandler("source", DemoConfig(base=2), source)
            setup = pipeline.add_block("setup", 1)
            if setup is None:
                raise AssertionError("add_block should return a block")
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline()
            copied = tmp_path / "copied"
            shutil.copytree(source, copied)

            # When the user adopts the copy and leaves the backup response empty
            with patch("builtins.input", side_effect=["yes", ""]):
                loaded = PipelineHandler.load_pipeline(copied, forced_deleting=True, trust_project=True)

            # Then the loading path is the root and backup is disabled
            self.assertEqual(loaded.project_root, copied)
            self.assertIsNone(loaded.pipeline_backup_root)
            self.assertEqual(loaded.get_value("seed"), 3)

    def test_load_pipeline_from_backup_restores_into_work_root_after_confirmation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            backup = tmp_path / "backup"
            pipeline = PipelineHandler(
                "source",
                DemoConfig(base=2),
                work,
                pipeline_backup_directory=backup,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("disk_write", 2)
            block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            pipeline.save_pipeline()

            stale_file = work / "stale.txt"
            stale_file.write_text("stale", encoding="utf-8")

            with patch("builtins.input", return_value="yes") as mocked_input:
                loaded = PipelineHandler.load_pipeline(backup, trust_project=True)

            self.assertEqual(mocked_input.call_count, 1)
            self.assertEqual(loaded.project_root, work)
            self.assertFalse(stale_file.exists())
            self.assertEqual(loaded.get_value("saved_blob"), "value=3")
            log_text = loaded.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn("Pipeline project directory has been copied from backup path", log_text)
            self.assertIn("Pipeline has been loaded from the project root", log_text)

    def test_load_pipeline_from_backup_with_forced_deleting_skips_prompt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            backup = tmp_path / "backup"
            pipeline = PipelineHandler(
                "source",
                DemoConfig(base=2),
                work,
                pipeline_backup_directory=backup,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline()

            (work / "stale.txt").write_text("stale", encoding="utf-8")

            with patch("builtins.input", side_effect=AssertionError("input should not be called")):
                loaded = PipelineHandler.load_pipeline(backup, forced_deleting=True, trust_project=True)

            self.assertEqual(loaded.project_root, work)
            self.assertEqual(loaded.get_value("seed"), 3)

    def test_load_pipeline_from_backup_refusal_keeps_work_tree_untouched(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            backup = tmp_path / "backup"
            pipeline = PipelineHandler(
                "source",
                DemoConfig(base=2),
                work,
                pipeline_backup_directory=backup,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline()

            stale_file = work / "stale.txt"
            stale_file.write_text("stale", encoding="utf-8")

            with patch("builtins.input", return_value="no"):
                with self.assertRaises(PersistenceError):
                    PipelineHandler.load_pipeline(backup, trust_project=True)

            self.assertTrue(stale_file.exists())

    def test_load_pipeline_rejects_malformed_payload_before_replacing_work_tree(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            backup = tmp_path / "backup"
            pipeline = PipelineHandler(
                "source",
                DemoConfig(base=2),
                work,
                pipeline_backup_directory=backup,
            )
            setup = pipeline.add_block("setup", 1)
            assert setup is not None
            setup.register_function(produce_seed, ["seed"])
            pipeline.save_pipeline()
            sentinel = work / "unsaved.txt"
            sentinel.write_text("keep me", encoding="utf-8")

            state_path = backup / "pipeline_state.pkl"
            with state_path.open("rb") as handle:
                payload = pickle.load(handle)
            del payload["nodes"][0]["functions"]
            with state_path.open("wb") as handle:
                pickle.dump(payload, handle)

            with self.assertRaises(PersistenceError):
                PipelineHandler.load_pipeline(backup, forced_deleting=True, trust_project=True)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")

    def test_load_pipeline_wraps_corrupt_pickle_as_persistence_error(self) -> None:
        with TemporaryDirectory() as temp_dir:
            bundle = Path(temp_dir)
            (bundle / "pipeline_state.pkl").write_bytes(b"not a pickle")

            with self.assertRaises(PersistenceError):
                PipelineHandler.load_pipeline(bundle, trust_project=True)

    def test_pipeline_rejects_overlapping_backup_directory(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)

            with self.assertRaises(RegistrationError):
                PipelineHandler(
                    "source",
                    DemoConfig(base=2),
                    tmp_path / "work",
                    pipeline_backup_directory=tmp_path / "work" / "backup",
                )

    def test_save_pipeline_logs_project_root_and_backup_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            backup = tmp_path / "backup"
            pipeline = PipelineHandler(
                "source",
                DemoConfig(base=2),
                work,
                pipeline_backup_directory=backup,
            )
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            pipeline.save_pipeline()

            log_text = pipeline.logger.log_file_path.read_text(encoding="utf-8")
            self.assertIn(f"Pipeline has been saved to project root: {work}", log_text)
            self.assertIn(f"Pipeline has been saved to project backup path: {backup}", log_text)

    def test_explicit_save_destination_loads_as_known_backup(self) -> None:
        with TemporaryDirectory() as temp_dir:
            # Given a pipeline explicitly saved outside its project root
            tmp_path = Path(temp_dir)
            work = tmp_path / "work"
            saved_copy = tmp_path / "saved-copy"
            pipeline = PipelineHandler("source", DemoConfig(base=2), work)
            setup = pipeline.add_block("setup", 1)
            if setup is None:
                raise AssertionError("add_block should return a block")
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline(saved_copy)

            # When that explicit save destination is loaded
            with patch(
                "builtins.input",
                side_effect=AssertionError("manual-copy prompt should not be called"),
            ):
                loaded = PipelineHandler.load_pipeline(
                    saved_copy,
                    forced_deleting=True,
                    trust_project=True,
                )

            # Then it behaves as the recorded backup for the original project root
            self.assertEqual(loaded.project_root, work)
            self.assertEqual(loaded.pipeline_backup_root, saved_copy)
            self.assertEqual(loaded.get_value("seed"), 3)

    def test_attached_sibling_child_can_read_parent_visible_value_via_get_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")

            producer_child = PipelineHandler("producer", DemoConfig(base=2), tmp_path / "producer")
            producer_block = producer_child.add_block("setup", 1)
            producer_block.register_function(produce_seed, ["seed"])
            producer_child.run_all()
            root.add_child_pipeline(producer_child, 10)

            consumer_child = PipelineHandler("consumer", DemoConfig(base=2), tmp_path / "consumer")
            root.add_child_pipeline(consumer_child, 20)

            self.assertEqual(consumer_child.get_value("seed"), 3)

    def test_run_all_sibling_child_can_consume_descendant_output_from_earlier_child(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")

            parent_child = PipelineHandler("producer_parent", DemoConfig(base=2), tmp_path / "producer_parent")
            grandchild = PipelineHandler("grandchild", DemoConfig(base=2), tmp_path / "grandchild")
            grandchild_block = grandchild.add_block("setup", 1)
            grandchild_block.register_function(produce_seed, ["seed"])
            parent_child.add_child_pipeline(grandchild, 1)

            consumer_child = PipelineHandler("consumer", DemoConfig(base=2), tmp_path / "consumer")
            consumer_block = consumer_child.add_block("consume", 1)
            consumer_block.register_function(branch_left, ["left"])

            root.add_child_pipeline(parent_child, 10)
            root.add_child_pipeline(consumer_child, 20)
            root.run_all()

            self.assertEqual(root.get_value("seed"), 3)
            self.assertEqual(root.get_value("left"), 13)

    def test_downstream_sibling_child_can_consume_deep_descendant_output(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")

            middle = PipelineHandler("middle", DemoConfig(base=2), tmp_path / "middle")
            deep_child = PipelineHandler("deep_child", DemoConfig(base=2), tmp_path / "deep_child")
            deep_block = deep_child.add_block("setup", 1)
            deep_block.register_function(produce_seed, ["seed"])
            middle.add_child_pipeline(deep_child, 1)

            consumer = PipelineHandler("consumer", DemoConfig(base=2), tmp_path / "consumer")
            consumer_block = consumer.add_block("consume", 1)
            consumer_block.register_function(branch_left, ["left"])

            root.add_child_pipeline(middle, 10)
            root.add_child_pipeline(consumer, 20)
            root.run_all()

            self.assertEqual(root.get_value("left"), 13)

    def test_set_constant_value_is_visible_to_child_during_run_all(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            child = PipelineHandler("child", DemoConfig(base=2), tmp_path / "child")
            child_block = child.add_block("consume_manual", 1)
            child_block.register_function(branch_left, ["left"], param_mapping={"seed": "sparse_index_list"})
            parent.add_child_pipeline(child, 10)

            parent.set_constant_value("sparse_index_list", 5)
            parent.run_all()

            self.assertEqual(parent.get_value("left"), 15)

    def test_set_constant_value_before_create_atom_child_pipeline_is_visible_during_run_all(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("parent", DemoConfig(base=2), tmp_path / "parent")
            pipeline.set_constant_value("sparse_index_list", 5)

            pipeline.create_atom_child_pipeline(
                child_name="alpha_beta",
                execution_priority=5.0,
                target_function=branch_left,
                output_variable_names=["left"],
                param_mapping_dct={"seed": "sparse_index_list"},
                forced=True,
            )

            pipeline.run_all()

            self.assertEqual(pipeline.get_value("left"), 15)

    def test_manual_value_survives_upstream_sibling_child_run(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")

            producer_child = PipelineHandler("producer", DemoConfig(base=2), tmp_path / "producer")
            producer_block = producer_child.add_block("setup", 1)
            producer_block.register_function(produce_seed, ["seed"])

            consumer_child = PipelineHandler("consumer", DemoConfig(base=2), tmp_path / "consumer")
            root.add_child_pipeline(producer_child, 10)
            root.add_child_pipeline(consumer_child, 20)

            consumer_child.set_constant_value("sparse_index_list", 5)
            producer_child.run_all()

            self.assertEqual(consumer_child.get_constant_value("sparse_index_list"), 5)

    def test_child_set_config_does_not_propagate_to_parent_or_sibling(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp_path / "root")
            producer_child = PipelineHandler("producer", DemoConfig(base=2), tmp_path / "producer")
            consumer_child = PipelineHandler("consumer", DemoConfig(base=2), tmp_path / "consumer")

            root.add_child_pipeline(producer_child, 10)
            root.add_child_pipeline(consumer_child, 20)

            producer_child.set_configs({"selected_close_col": "Close"})

            with self.assertRaises(ResolutionError):
                root.get_config_value("selected_close_col")
            with self.assertRaises(ResolutionError):
                consumer_child.get_config_value("selected_close_col")
            self.assertEqual(producer_child.get_config_value("selected_close_col"), "Close")

    def test_create_atom_child_pipeline_builds_and_attaches_scoped_child(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler(
                "parent",
                {"prefix": "P", "part_a": "A", "part_b": "B", "flag": True},
                tmp_path / "parent",
            )

            child = parent.create_atom_child_pipeline(
                child_name="child_join",
                execution_priority=10.0,
                target_function=join_with_variadics,
                gate_config="flag",
                expected_value=True,
                output_variable_names=["joined"],
                param_mapping_dct={"prefix": "prefix"},
                kwargs_dct={"x": "part_b"},
                args_lst=("part_a",),
                forced=True,
                block_priority=5.0,
            )

            child = parent.get_child_pipeline("child_join")
            self.assertIs(parent.get_child_pipeline("child_join"), child)
            self.assertEqual(child.get_config_value("prefix"), "P")
            self.assertEqual(child.get_config_value("flag"), True)

            run = parent.run_all()

            self.assertEqual(run.status, "success")
            self.assertEqual(parent.get_value("joined"), "P|A|B")

    def test_create_atom_child_pipeline_warns_for_parent_visible_unmapped_input(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"value": 1}, tmp_path / "parent")

            parent.create_atom_child_pipeline(
                child_name="child_warn",
                execution_priority=10.0,
                target_function=implicit_input,
                output_variable_names=["result"],
                forced=True,
            )

            log_text = (tmp_path / "parent" / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("may be resolved implicitly", log_text)

    def test_create_atom_child_pipeline_can_pass_literal_none_via_param_mapping(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"base_value": 7}, tmp_path / "parent")

            parent.create_atom_child_pipeline(
                child_name="child_none_mapping",
                execution_priority=10.0,
                target_function=combine_optional_value,
                output_variable_names=["result"],
                param_mapping_dct={
                    "base": "base_value",
                    "optional_value": None,
                },
                forced=True,
            )

            parent.run_all()

            self.assertEqual(parent.get_value("result"), 7)

    def test_create_atom_child_pipeline_accepts_param_mapping_alias(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"base_value": 7}, tmp_path / "parent")

            parent.create_atom_child_pipeline(
                child_name="child_param_mapping_alias",
                execution_priority=10.0,
                target_function=combine_optional_value,
                output_variable_names=["result"],
                param_mapping={
                    "base": "base_value",
                    "optional_value": None,
                },
                forced=True,
            )

            parent.run_all()

            self.assertEqual(parent.get_value("result"), 7)

    def test_create_atom_child_pipeline_rejects_both_param_mapping_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"base_value": 7}, tmp_path / "parent")

            with self.assertRaises(RegistrationError):
                parent.create_atom_child_pipeline(
                    child_name="child_param_mapping_conflict",
                    execution_priority=10.0,
                    target_function=combine_optional_value,
                    output_variable_names=["result"],
                    param_mapping={"base": "base_value"},
                    param_mapping_dct={"base": "base_value"},
                    forced=True,
                )

    def test_create_atom_child_pipeline_supports_positional_arguments_without_configuration(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"base_value": 7}, tmp_path / "parent")

            parent.create_atom_child_pipeline(
                "child_legacy_positional",
                10.0,
                combine_optional_value,
                None,
                True,
                ["result"],
                None,
                {"base": "base_value", "optional_value": None},
                None,
                None,
                True,
                10.0,
            )

            parent.run_all()

            self.assertEqual(parent.get_value("result"), 7)

    def test_create_atom_child_pipeline_warns_for_parent_disk_backed_input_pitfall(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=1), tmp_path / "parent")
            setup = parent.add_block("setup", 1)
            setup.register_function(produce_seed, ["shared"], save_to_disk=["shared"])
            self.assertNotIn("shared", parent.artifact_registry)

            parent.create_atom_child_pipeline(
                child_name="child_warn",
                execution_priority=10.0,
                target_function=mutate_disk_backed_input,
                output_variable_names=["result"],
                param_mapping_dct={"shared": "shared"},
                forced=True,
            )

            child = parent.get_child_pipeline("child_warn")
            self.assertEqual(child._declared_disk_backed_output_names(), set())
            log_text = (tmp_path / "parent" / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn("in-function mutations will not persist", log_text)

    def test_create_atom_child_pipeline_rejects_invalid_save_to_disk_names(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {"prefix": "P"}, tmp_path / "parent")

            with self.assertRaises(RegistrationError):
                parent.create_atom_child_pipeline(
                    child_name="bad_child",
                    execution_priority=10.0,
                    target_function=join_with_variadics,
                    output_variable_names=["joined"],
                    save_to_disk_lst=["missing_output"],
                    param_mapping_dct={"prefix": "prefix"},
                    forced=True,
                )

    def test_create_atom_child_pipeline_ignores_positional_output_slots(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=8), tmp_path / "parent")

            parent.create_atom_child_pipeline(
                child_name="ignored_outputs",
                execution_priority=10.0,
                target_function=atom_outputs_with_ignored_slots,
                output_variable_names=["_", "o2e_root", "_", "bce"],
                save_to_disk_lst=["o2e_root"],
                forced=True,
            )
            run = parent.run_all()

            child = parent.get_child_pipeline("ignored_outputs")
            registration = child.blocks[0].functions[0]
            self.assertEqual(
                registration.output_names,
                ["_", "o2e_root", "_", "bce"],
            )
            self.assertEqual(child.list_declared_outputs(), {"o2e_root", "bce"})
            self.assertEqual(parent.get_value("o2e_root"), 8)
            self.assertEqual(parent.get_value("bce"), 4.0)
            self.assertNotIn("_", parent.list_declared_outputs())
            self.assertNotIn("_", parent.para_value_dict)
            self.assertNotIn("_", run.produced_outputs)

    def test_create_atom_child_pipeline_rejects_ignored_disk_output(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=8), tmp_path / "parent")

            with self.assertRaisesRegex(
                RegistrationError,
                "Ignored output marker '_' cannot be included in save_to_disk_lst",
            ):
                parent.create_atom_child_pipeline(
                    child_name="ignored_output",
                    execution_priority=10.0,
                    target_function=produce_seed,
                    output_variable_names=["_"],
                    save_to_disk_lst=["_"],
                    forced=True,
                )

            self.assertNotIn("ignored_output", parent.nodes_by_name)

    def test_failed_atom_function_registration_preserves_existing_atom(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=8), tmp_path / "parent")
            parent.create_atom_child_pipeline(
                child_name="pair_atom",
                execution_priority=10.0,
                target_function=pair,
                output_variable_names=["left", "right"],
                param_mapping={"seed": "base"},
                forced=True,
            )
            parent.run_all()
            original = parent.get_child_pipeline("pair_atom")

            with self.assertRaisesRegex(
                RegistrationError,
                "Failed to register target function for atom pipeline 'pair_atom'",
            ):
                parent.create_atom_child_pipeline(
                    child_name="pair_atom",
                    execution_priority=10.0,
                    target_function=pair,
                    output_variable_names=["only_one"],
                    param_mapping={"seed": "base"},
                    forced=True,
                )

            self.assertIs(parent.get_child_pipeline("pair_atom"), original)
            self.assertEqual(parent.get_value("left"), 8)
            self.assertEqual(parent.get_value("right"), 9)

    def test_child_standalone_run_updates_parent_visible_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=3, factor=4), tmp_path / "parent")
            setup = parent.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            final = parent.add_block("final", 3)
            final.register_function(multiply, ["scaled_total"])

            child = PipelineHandler("child", DemoConfig(base=100, factor=1), tmp_path / "child")
            child_block = child.add_block("child_block", 1)
            child_block.register_function(child_value, ["seed"])
            parent.add_child_pipeline(child, 2)

            parent.run_until("setup")
            child.run_all()

            self.assertEqual(parent.get_value("seed"), 104)
            self.assertNotIn("scaled_total", parent.para_value_dict)

    def test_run_until_supports_nested_child_block_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=3, factor=4), tmp_path / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("modeling_pipeline", DemoConfig(base=100, factor=1), tmp_path / "child")
            predictor_components = child.add_block("predictor_components", 10)
            predictor_components.register_function(branch_left, ["left"])
            later = child.add_block("predictor_training", 20)
            later.register_function(branch_right, ["right"])

            root.add_child_pipeline(child, 70)
            root.run_until("modeling_pipeline", "predictor_components")

            self.assertEqual(root.get_value("seed"), 4)
            self.assertEqual(root.get_value("left"), 14)
            self.assertNotIn("right", root.para_value_dict)

    def test_run_until_executes_explicit_same_group_target(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("root", DemoConfig(base=2), Path(temp_dir))
            pipeline.add_block("first", 0).register_function(produce_seed, ["first_out"])
            pipeline.add_block("chosen", 0.5).register_function(produce_seed, ["chosen_out"])
            pipeline.add_block("later", 1).register_function(produce_seed, ["later_out"])

            record = pipeline.run_until("chosen")
            self.assertEqual(record.status, "success")
            self.assertEqual(record.executed_blocks, ["chosen"])
            self.assertEqual(pipeline.get_value("chosen_out"), 3)
            self.assertFalse(pipeline.has_visible_output("first_out"))
            self.assertFalse(pipeline.has_visible_output("later_out"))

            record = pipeline.run_until("later")
            self.assertEqual(record.executed_blocks, ["first", "later"])
            self.assertEqual(pipeline.get_value("later_out"), 3)

    def test_nested_run_until_skips_parent_peers_in_child_priority_group(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp / "root")
            root.add_block("peer", 5.1).register_function(produce_seed, ["peer_out"])
            child = PipelineHandler("child", DemoConfig(base=2), tmp / "child")
            child.add_block("first", 0).register_function(produce_seed, ["first_out"])
            child.add_block("chosen", 0.5).register_function(produce_seed, ["chosen_out"])
            root.add_child_pipeline(child, 5.5)

            record = root.run_until("child", "chosen")
            self.assertEqual(record.executed_blocks, ["chosen"])
            self.assertEqual(root.get_value("chosen_out"), 3)
            self.assertFalse(root.has_visible_output("peer_out"))
            self.assertFalse(root.has_visible_output("first_out"))

    def test_run_block_supports_nested_child_block_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=3, factor=4), tmp_path / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("modeling_pipeline", DemoConfig(base=100, factor=1), tmp_path / "child")
            predictor_components = child.add_block("predictor_components", 10)
            predictor_components.register_function(branch_left, ["left"])
            later = child.add_block("predictor_training", 20)
            later.register_function(branch_right, ["right"])

            root.add_child_pipeline(child, 70)
            root.run_until("setup")
            parent_runs = len(root.run_history)
            record = root.run_block("modeling_pipeline", "predictor_components")

            self.assertEqual(record.executed_blocks, ["predictor_components"])
            self.assertEqual(len(root.run_history), parent_runs)
            self.assertEqual(root.get_value("seed"), 4)
            self.assertEqual(root.get_value("left"), 14)
            self.assertNotIn("right", root.para_value_dict)

    def test_run_from_supports_nested_child_block_path_and_continues_root_tail(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=3, factor=4), tmp_path / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])

            child = PipelineHandler("modeling_pipeline", DemoConfig(base=100, factor=1), tmp_path / "child")
            predictor_components = child.add_block("predictor_components", 10)
            predictor_components.register_function(branch_left, ["left"])
            later = child.add_block("predictor_training", 20)
            later.register_function(branch_right, ["right"])
            root.add_child_pipeline(child, 70)

            final = root.add_block("final", 80)
            final.register_function(combine, ["total"])

            root.run_until("setup")
            root.run_from("modeling_pipeline", "predictor_components")

            self.assertEqual(root.get_value("left"), 14)
            self.assertEqual(root.get_value("right"), 24)
            self.assertEqual(root.get_value("total"), 38)

    def test_nested_run_from_preserves_earlier_child_outputs_needed_by_later_child_block(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=3, factor=4), tmp_path / "root")
            child = PipelineHandler("modeling_pipeline", DemoConfig(base=100, factor=1), tmp_path / "child")
            first = child.add_block("predictor_components", 10)
            first.register_function(produce_seed, ["seed"])
            second = child.add_block("predictor_training", 20)
            second.register_function(branch_left, ["left"])
            root.add_child_pipeline(child, 70)

            root.run_all()
            root.run_from("modeling_pipeline", "predictor_training")

            self.assertEqual(root.get_value("left"), 111)

    def test_output_name_conflicting_with_config_is_skipped(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("conflict", DemoConfig(base=2), tmp_path)
            block = pipeline.add_block("setup", 1)

            registration = block.register_function(produce_seed, ["base"])

            self.assertIsNone(registration)
            self.assertEqual(len(block.functions), 0)

    def test_existing_state_is_restored_after_execution_failure(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("restore", DemoConfig(base=2, factor=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            failing = pipeline.add_block("failing", 2)
            failing.register_function(needs_missing, ["x"])

            with self.assertRaises(ResolutionError):
                pipeline.run_all()

            self.assertEqual(pipeline.get_value("seed"), 3)

    def test_successful_earlier_outputs_remain_after_later_failure_in_same_run(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("partial-failure", DemoConfig(base=2, factor=4), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            failing = pipeline.add_block("failing", 2)
            failing.register_function(needs_missing, ["x"])

            with self.assertRaises(ResolutionError):
                pipeline.run_all()

            self.assertEqual(pipeline.get_value("seed"), 3)

    def test_top_level_gate_block_export_is_correct(self) -> None:
        self.assertIs(TopLevelGateBlock, GateBlock)

    def test_unknown_node_raises_registration_error(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("missing-node", DemoConfig(base=1), tmp_path)

            with self.assertRaises(RegistrationError):
                pipeline.run_block("missing")

    def test_gate_skip_cleans_previous_disk_artifacts(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate-clean", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            block = pipeline.add_block("save", 2)
            block.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            pipeline.set_gate_block(always_skip)

            pipeline.run_all()

            artifact_dir = tmp_path / "artifacts"
            artifact_files = list(artifact_dir.rglob("*")) if artifact_dir.exists() else []
            self.assertFalse(any(path.is_file() for path in artifact_files))

    def test_print_capture_flushes_captured_prints_on_exception(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("print-fail", {}, tmp_path)
            failing = pipeline.add_block("failing", 1)
            failing.register_function(print_then_fail, ["never_written"])

            with self.assertRaises(ExecutionError):
                pipeline.run_block("failing")

            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertIn(" PRINT printed-before-failure", log_text)

    def test_keyboard_interrupt_marks_run_record_failed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("ki", {}, tmp_path)
            interrupting = pipeline.add_block("interrupting", 1)
            interrupting.register_function(interrupting_print_step, ["never_written"])
            executed_thread_ids: list[int] = []
            pipeline.set_constant_value("executed_thread_ids", executed_thread_ids)

            with self.assertRaises(KeyboardInterrupt):
                pipeline.run_block("interrupting")

            self.assertEqual(pipeline.run_history[-1].status, "failed")
            self.assertIsNotNone(pipeline.run_history[-1].finished_at)

    def test_save_pipeline_leaves_no_tmp_files(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("atomic-save", DemoConfig(base=1), tmp_path / "project")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)

            self.assertTrue((save_dir / "pipeline_state.pkl").exists())
            self.assertTrue((save_dir / "config.pkl").exists())
            self.assertFalse(list(save_dir.glob("*.tmp")))

    def test_load_pipeline_builds_pipeline_once(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "single-build",
                DemoConfig(base=1),
                tmp_path / "project",
            )
            pipeline.add_block("setup", 1).register_function(produce_seed, ["seed"])
            pipeline.run_all()
            pipeline.save_pipeline(tmp_path / "bundle")

            build_calls: list[int] = []

            def counting_from_payload(
                cls,
                payload,
                project_root,
                parent=None,
                *,
                verbose=False,
                auto_resolve_placeholders=True,
            ):
                build_calls.append(1)
                return original_from_payload(
                    cls,
                    payload,
                    project_root,
                    parent,
                    verbose=verbose,
                    auto_resolve_placeholders=auto_resolve_placeholders,
                )

            original_from_payload = PipelineHandler._from_payload.__func__
            with patch.object(
                PipelineHandler,
                "_from_payload",
                classmethod(counting_from_payload),
            ):
                loaded = PipelineHandler.load_pipeline(
                    tmp_path / "bundle",
                    forced_deleting=True,
                    trust_project=True,
                )

            self.assertEqual(loaded.get_value("seed"), 2)
            self.assertEqual(len(build_calls), 1)

    def test_save_pipeline_removes_tmp_file_on_failure(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("atomic-fail", DemoConfig(base=1), tmp_path / "project")
            block = pipeline.add_block("setup", 1)
            block.register_function(produce_seed, ["seed"])
            pipeline.run_all()

            save_dir = tmp_path / "bundle"

            def fail_dump(*args: object, **kwargs: object) -> None:
                raise OSError("simulated disk full")

            with patch("mlpipelineholder.pipeline_holder.pickle.dump", side_effect=fail_dump):
                with self.assertRaises(OSError):
                    pipeline.save_pipeline(save_dir)

            self.assertFalse(list(save_dir.glob("*.tmp")))

    def test_gate_cleanup_confirmation_default_does_not_prompt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate-default", DemoConfig(base=2), tmp_path)
            pipeline.set_gate_block("base", expected_value=2)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("seed"), 3)
            pipeline.set_configs({"base": 99})

            with patch("builtins.input", side_effect=AssertionError("should not prompt")):
                run_record = pipeline.run_all()

            self.assertEqual(run_record.status, "skipped")
            self.assertIsNone(pipeline.get_value("seed"))

    def test_gate_cleanup_confirmation_yes_is_destructive(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate-yes", DemoConfig(base=2), tmp_path)
            pipeline.set_gate_block("base", expected_value=2)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            save = pipeline.add_block("save", 2)
            save.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            artifact_dir = tmp_path / "artifacts"
            self.assertTrue(any(path.is_file() for path in artifact_dir.rglob("*")))
            pipeline.set_configs({"base": 99})
            pipeline.gate_cleanup_confirmation = True

            with patch("builtins.input", return_value="y"):
                run_record = pipeline.run_all()

            self.assertEqual(run_record.status, "skipped")
            self.assertIsNone(pipeline.get_value("saved_blob"))
            self.assertFalse(any(path.is_file() for path in artifact_dir.rglob("*")))

    def test_gate_cleanup_confirmation_no_is_non_destructive(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate-no", DemoConfig(base=2), tmp_path)
            pipeline.set_gate_block("base", expected_value=2)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            save = pipeline.add_block("save", 2)
            save.register_function(save_text, ["saved_blob"], save_to_disk=["saved_blob"])
            pipeline.run_all()
            artifact_dir = tmp_path / "artifacts"
            self.assertTrue(any(path.is_file() for path in artifact_dir.rglob("*")))
            pipeline.set_configs({"base": 99})
            pipeline.gate_cleanup_confirmation = True

            with patch("builtins.input", return_value="n"):
                run_record = pipeline.run_all()

            self.assertEqual(run_record.status, "skipped")
            self.assertEqual(pipeline.get_value("saved_blob"), "value=3")
            self.assertTrue(any(path.is_file() for path in artifact_dir.rglob("*")))

    def test_gate_cleanup_confirmation_no_prompt_when_nothing_produced(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("gate-empty", DemoConfig(base=2), tmp_path)
            setup = pipeline.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            pipeline.gate_cleanup_confirmation = True
            pipeline.set_gate_block(always_skip)

            with patch("builtins.input", side_effect=AssertionError("should not prompt")):
                run_record = pipeline.run_all()

            self.assertEqual(run_record.status, "skipped")

    def test_torch_load_weights_only_stamped_and_persisted_per_pipeline(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            parent = PipelineHandler("parent", {}, tmp_path / "project")
            child_a = PipelineHandler(
                "child_a",
                {},
                tmp_path / "children" / "child_a",
                torch_load_weights_only=True,
            )
            child_b = PipelineHandler(
                "child_b",
                {},
                tmp_path / "children" / "child_b",
                torch_load_weights_only=False,
            )
            parent.add_child_pipeline(child_a, 10.0)
            parent.add_child_pipeline(child_b, 20.0)
            block_a = child_a.add_block("torch_a", 1)
            block_a.register_function(build_torch_model, ["model_a"], save_to_disk=["model_a"])
            block_b = child_b.add_block("torch_b", 1)
            block_b.register_function(build_torch_model, ["model_b"], save_to_disk=["model_b"])
            parent.run_all()

            record_a = child_a.artifact_registry["model_a"]
            record_b = child_b.artifact_registry["model_b"]
            self.assertTrue(record_a.torch_load_weights_only)
            self.assertFalse(record_b.torch_load_weights_only)

            save_dir = tmp_path / "bundle"
            parent.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            loaded_a = loaded.get_child_pipeline("child_a")
            loaded_b = loaded.get_child_pipeline("child_b")

            self.assertTrue(loaded_a.torch_load_weights_only)
            self.assertFalse(loaded_b.torch_load_weights_only)
            self.assertTrue(loaded_a.artifact_registry["model_a"].torch_load_weights_only)
            self.assertFalse(loaded_b.artifact_registry["model_b"].torch_load_weights_only)

    def test_torch_artifact_load_honors_stamped_weights_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler(
                "torch-stamp",
                {},
                tmp_path / "project",
                torch_load_weights_only=True,
            )
            block = pipeline.add_block("torch", 1)
            block.register_function(build_torch_model, ["model"], save_to_disk=["model"])
            pipeline.run_all()

            with patch("torch.load") as mocked_load:
                mocked_load.return_value = "loaded-tensor"
                value = pipeline.get_value("model")

            self.assertEqual(value, "loaded-tensor")
            self.assertEqual(mocked_load.call_args.kwargs["weights_only"], True)


class StrictModeTests(unittest.TestCase):
    def _strict_pipeline(self, tmp_path: Path, config: Any = None) -> PipelineHandler:
        return PipelineHandler(
            "strict-root",
            {} if config is None else config,
            tmp_path,
            strict_mode=True,
        )

    def _log_text(self, tmp_path: Path) -> str:
        log_file = tmp_path / "metadata" / "pipeline.log"
        return log_file.read_text(encoding="utf-8") if log_file.exists() else ""

    def test_strict_mode_registration_check7_kwargs_without_kwargs_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_kwargs("default_kwargs", {"neg_exp": "src_col"})
            with self.assertRaises(RegistrationError):
                block.register_function(
                    strict_target_no_kwargs,
                    ["out"],
                    var_kw_name="default_kwargs",
                    param_mapping={"output_df": "src_col"},
                )

    def test_non_strict_mode_registration_check7_kwargs_without_kwargs_warns(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("loose", {}, tmp_path)
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_kwargs("default_kwargs", {"neg_exp": "src_col"})
            block.register_function(
                strict_target_no_kwargs,
                ["out"],
                var_kw_name="default_kwargs",
                param_mapping={"output_df": "src_col"},
            )
            self.assertIn("no **kwargs parameter", self._log_text(tmp_path))

    def test_strict_mode_registration_check8_kwargs_key_conflicts_with_explicit_param(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_kwargs("default_kwargs", {"target_col": "src_col"})
            with self.assertRaises(RegistrationError):
                block.register_function(
                    strict_target,
                    ["out"],
                    var_kw_name="default_kwargs",
                    param_mapping={"output_df": "src_col"},
                )

    def test_strict_mode_registration_check9_gate_config_not_found_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            with self.assertRaises(RegistrationError):
                pipeline.create_atom_child_pipeline(
                    child_name="g",
                    execution_priority=10.0,
                    target_function=strict_target,
                    gate_config="missing_gate_field",
                    expected_value=None,
                    output_variable_names="out",
                    param_mapping={"output_df": "other", "target_col": "other2"},
                )

    def test_non_strict_mode_registration_check9_gate_config_not_found_warns_without_autocreate(self) -> None:
        with TemporaryDirectory() as temp_dir:
            # Given: a non-strict pipeline registers an atom with a missing gate field.
            pipeline = PipelineHandler("loose", {}, Path(temp_dir))

            # When: the atom is created.
            pipeline.create_atom_child_pipeline(
                child_name="g",
                execution_priority=10.0,
                target_function=strict_target,
                gate_config="missing_gate_field",
                expected_value=None,
                output_variable_names="out",
                param_mapping={"output_df": "other", "target_col": "other2"},
            )

            # Then: registration warns but leaves the missing gate field absent.
            child = pipeline.get_child_pipeline("g")
            log_text = (Path(temp_dir) / "metadata" / "pipeline.log").read_text(encoding="utf-8")
            self.assertNotIn("missing_gate_field", child.get_full_config())
            self.assertIn("Gate config 'missing_gate_field' is not found", log_text)

    def test_strict_mode_registration_check10_param_mapping_value_not_found_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            block = pipeline.add_block("b", 1)
            with self.assertRaises(RegistrationError):
                block.register_function(
                    strict_target,
                    ["out"],
                    param_mapping={"output_df": "other", "target_col": "nonexistent_value"},
                )

    def test_strict_mode_registration_check10_none_mapping_exempt(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_function(
                strict_target,
                ["out"],
                param_mapping={"output_df": "src_col", "target_col": None},
            )

    def test_strict_mode_registration_check11_kwargs_value_not_found_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_kwargs("default_kwargs", {"neg_exp": "nonexistent_kwarg_value"})
            with self.assertRaises(RegistrationError):
                block.register_function(
                    strict_target,
                    ["out"],
                    var_kw_name="default_kwargs",
                    param_mapping={"output_df": "src_col"},
                )

    def test_strict_mode_registration_check12_param_mapping_key_not_in_function_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            with self.assertRaises(RegistrationError):
                block.register_function(
                    strict_target,
                    ["out"],
                    param_mapping={"output_df": "src_col", "not_a_real_param": "src_col"},
                )

    def test_non_strict_mode_registration_check12_param_mapping_key_not_in_function_warns(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("loose", {}, tmp_path)
            pipeline.set_configs({"src_col": "x"})
            block = pipeline.add_block("b", 1)
            block.register_function(
                strict_target,
                ["out"],
                param_mapping={"output_df": "src_col", "not_a_real_param": "src_col"},
            )
            self.assertIn("not a parameter", self._log_text(tmp_path))

    def test_strict_mode_cascades_to_pre_attached_descendants(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            grandparent = PipelineHandler("gp", {}, tmp / "gp", strict_mode=True)
            parent = PipelineHandler("parent", {}, tmp / "parent")
            child = PipelineHandler("child", {}, tmp / "parent" / "child")
            parent.add_child_pipeline(child, 10.0)
            self.assertFalse(child.strict_mode)
            grandparent.add_child_pipeline(parent, 20.0)
            self.assertTrue(parent.strict_mode)
            self.assertTrue(child.strict_mode)

    def test_strict_mode_cascades_through_two_levels(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            grandparent = PipelineHandler("gp", {}, tmp / "gp", strict_mode=True)
            parent = PipelineHandler("parent", {}, tmp / "parent")
            child = PipelineHandler("child", {}, tmp / "parent" / "child")
            grandchild = PipelineHandler(
                "grandchild", {}, tmp / "parent" / "child" / "grandchild"
            )
            child.add_child_pipeline(grandchild, 10.0)
            parent.add_child_pipeline(child, 10.0)
            grandparent.add_child_pipeline(parent, 20.0)
            self.assertTrue(parent.strict_mode)
            self.assertTrue(child.strict_mode)
            self.assertTrue(grandchild.strict_mode)

    def test_strict_mode_inherited_by_attached_children(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = self._strict_pipeline(Path(temp_dir))
            child = PipelineHandler("child", {}, Path(temp_dir) / "children" / "child")
            pipeline.add_child_pipeline(child, 10.0)
            self.assertTrue(child.strict_mode)
            child_block = child.add_block("cb", 1)
            with self.assertRaises(RegistrationError):
                child_block.register_function(
                    strict_target,
                    ["out"],
                    param_mapping={"output_df": "other", "target_col": "missing_value"},
                )

    def test_strict_mode_saved_and_loaded(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = self._strict_pipeline(tmp / "project")
            pipeline.set_configs({"src_col": "x", "real_col": "y"})
            block = pipeline.add_block("b", 1)
            block.register_function(
                strict_target,
                ["out"],
                param_mapping={"output_df": "src_col", "target_col": "real_col"},
            )
            save_dir = tmp / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(save_dir, forced_deleting=True, trust_project=True)
            self.assertTrue(loaded.strict_mode)

    def test_strict_mode_attach_cross_boundary_conflict_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            parent.set_configs({"shared_name": 1})
            child = PipelineHandler("child", {}, tmp / "children" / "child")
            child.set_constant_value("shared_name", 2)
            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 10.0)
            self.assertIsNone(child.parent_pipeline)

    def test_strict_mode_attach_same_type_conflicts_allowed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            parent.set_configs({"shared": 1})
            child = PipelineHandler("child", {"shared": 2}, tmp / "children" / "child")
            parent.add_child_pipeline(child, 10.0)
            self.assertEqual(child.parent_pipeline, parent)

    def test_strict_mode_attach_child_config_vs_parent_declared_output_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            upstream = parent.add_block("upstream", 10.0)
            upstream.register_function(produce_two, ["beta", "max_error_weight"])
            child = PipelineHandler("child", {"beta": 2}, tmp / "children" / "child")
            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 20.0)
            self.assertIsNone(child.parent_pipeline)

    def test_unmapped_input_matching_sibling_declared_output_warns(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            dr = PipelineHandler("dr_pipeline", {}, tmp / "dr")
            reader = PipelineHandler("read_etfs_df", {}, tmp / "dr" / "read_etfs_df")
            reader_block = reader.add_block("read_etfs_df_block", 10.0)
            reader_block.register_function(
                read_feather, ["etfs_df"], save_to_disk=["etfs_df"]
            )
            dr.add_child_pipeline(reader, 13.0)
            proc = PipelineHandler("pre_process_etfs", {}, tmp / "dr" / "pre_process_etfs")
            dr.add_child_pipeline(proc, 30.0)
            proc_block = proc.add_block("pre_process_etfs_block", 10.0)
            proc_block.register_function(consume_etfs_df, ["etfs_df"])
            log_text = (tmp / "dr" / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("unmapped input", log_text)

    def test_strict_mode_attach_two_level_sibling_declared_output_visible(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            dr = PipelineHandler("dr_pipeline", {}, tmp / "dr")
            reader = PipelineHandler("read_etfs_df", {}, tmp / "dr" / "read_etfs_df")
            reader_block = reader.add_block("read_etfs_df_block", 10.0)
            reader_block.register_function(
                read_feather, ["etfs_df"], save_to_disk=["etfs_df"]
            )
            dr.add_child_pipeline(reader, 13.0)

            proc = PipelineHandler("pre_process_etfs", {}, tmp / "dr" / "pre_process_etfs")
            proc_block = proc.add_block("pre_process_etfs_block", 10.0)
            proc_block.register_kwargs("default_kwargs", {})
            proc_block.register_function(
                pre_process_etfs,
                ["etfs_df"],
                param_mapping={"etfs_df": "etfs_df"},
                var_kw_name="default_kwargs",
            )
            dr.add_child_pipeline(proc, 30.0)

            quant = PipelineHandler(
                "quant_pipeline", {}, tmp / "quant", strict_mode=True
            )
            quant.add_child_pipeline(dr, 10.0, forced=True)
            self.assertEqual(dr.parent_pipeline, quant)

    def test_strict_mode_attach_child_manual_vs_parent_declared_output_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            upstream = parent.add_block("upstream", 10.0)
            upstream.register_function(produce_two, ["beta", "max_error_weight"])
            child = PipelineHandler("child", {}, tmp / "children" / "child")
            child.set_constant_value("beta", 2)
            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 20.0)
            self.assertIsNone(child.parent_pipeline)

    def test_strict_mode_attach_allows_parent_declared_upstream_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            upstream = parent.add_block("upstream", 10.0)
            upstream.register_function(
                produce_two, ["beta", "max_error_weight"]
            )
            # The upstream block has declared beta/max_error_weight but has not
            # run yet; the child may still reference them when attaching.
            child = PipelineHandler("child", {}, tmp / "children" / "child")
            child_block = child.add_block("cb", 10.0)
            child_block.register_kwargs("default_kwargs", {"neg_exp": "beta"})
            child_block.register_function(
                strict_target,
                ["out"],
                var_kw_name="default_kwargs",
                param_mapping={"output_df": "max_error_weight"},
            )
            parent.add_child_pipeline(child, 20.0)
            self.assertEqual(child.parent_pipeline, parent)

    def test_strict_mode_attach_revalidates_child_registrations(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            child = PipelineHandler("child", {}, tmp / "children" / "child")
            block = child.add_block("cb", 1)
            block.register_function(
                strict_target,
                ["out"],
                param_mapping={"output_df": "other", "target_col": "missing_value"},
            )
            with self.assertRaises(RegistrationError):
                parent.add_child_pipeline(child, 10.0)
            self.assertIsNone(child.parent_pipeline)

    def test_strict_mode_attach_allows_gate_resolving_from_parent_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = self._strict_pipeline(tmp / "parent")
            parent.set_constant_value("gate_flag", True)
            child = PipelineHandler("child", {}, tmp / "children" / "child")
            block = child.add_block("cb", 1)
            block.register_function(
                strict_target, ["out"], param_mapping={"output_df": "gate_flag"}
            )
            child.set_gate_block("gate_flag", expected_value=True)
            parent.add_child_pipeline(child, 10.0)
            self.assertEqual(child.parent_pipeline, parent)

    def test_set_config_warns_and_skips_on_manual_value_collision(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("cfg", {}, tmp_path)
            pipeline.set_constant_value("manual_name", 1)
            pipeline.set_configs({"manual_name": 2})
            self.assertIn("manual value", (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8"))
            self.assertEqual(pipeline.get_constant_value("manual_name"), 1)

    def test_set_constant_value_deep_copies_mutable_object(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("copy", {}, Path(temp_dir))
            payload = {"symbol": "AAPL", "weight": 1.0}
            pipeline.set_constant_value("score_score_symbol_info", payload)
            payload["weight"] = 2.5
            self.assertEqual(
                pipeline.get_constant_value("score_score_symbol_info")["weight"], 1.0
            )

    def test_set_constant_value_copy_false_keeps_reference(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("nocopy", {}, tmp_path)
            payload = {"weight": 1.0}
            pipeline.set_constant_value("c", payload, copy=False)
            payload["weight"] = 2.5
            self.assertEqual(pipeline.get_constant_value("c")["weight"], 2.5)
            log_text = (tmp_path / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("copy=False", log_text)
            self.assertIn("mutated", log_text)

    def test_set_constant_value_immutable_skips_copy(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("imm", {}, Path(temp_dir))
            pipeline.set_constant_value("n", 42, verbose=True)
            self.assertEqual(pipeline.get_constant_value("n"), 42)

    def test_set_constant_value_to_disk_saves_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("todisk", {}, tmp / "project")
            pipeline.set_constant_value("big", {"a": 1}, to_disk=True)
            value = pipeline.get_constant_value("big")
            self.assertEqual(value, {"a": 1})
            self.assertIsInstance(pipeline.manual_values["big"], ArtifactRecord)
            self.assertIn("big", pipeline.artifact_registry)

    def test_set_constant_value_to_disk_raises_on_unserializable(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("todisk-fail", {}, tmp / "project")
            with self.assertRaises(PersistenceError):
                pipeline.set_constant_value(
                    "bad", lambda x: x, to_disk=True
                )

    def test_set_constant_value_to_disk_deletes_old_artifact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("todisk-del", {}, tmp / "project")
            pipeline.set_constant_value("big", {"a": 1}, to_disk=True)
            old_record = pipeline.manual_values["big"]
            self.assertTrue(Path(old_record.file_path).exists())
            pipeline.set_constant_value("big", {"a": 2}, to_disk=True)
            self.assertFalse(Path(old_record.file_path).exists())
            self.assertEqual(pipeline.get_constant_value("big"), {"a": 2})

    def test_set_constant_value_to_disk_verbose_info(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("todisk-info", {}, tmp / "project")
            pipeline.set_constant_value("big", {"a": 1}, to_disk=True, verbose=True)
            log_text = (tmp / "project" / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("saved to disk", log_text)

    def test_set_constant_value_deep_copy_verbose_info(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("copy-info", {}, tmp / "project")
            pipeline.set_constant_value("big", {"a": 1}, verbose=True)
            log_text = (tmp / "project" / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("deeply copied", log_text)

    def test_set_constant_value_copy_failure_raises_without_replacing(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("copy-warn", {}, Path(temp_dir) / "project")
            original = [1]
            pipeline.set_constant_value("u", original)

            class Uncopyable:
                def __deepcopy__(self, memo):
                    raise TypeError("cannot copy")

            with self.assertRaisesRegex(PersistenceError, "Cannot create an isolated copy"):
                pipeline.set_constant_value("u", Uncopyable())
            self.assertEqual(pipeline.get_constant_value("u"), [1])
            self.assertTrue(pipeline._constant_copy_policies["u"])

    def test_copy_true_constant_is_copied_for_function_and_getter(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("copy-use", {}, Path(temp_dir))
            payload = {"weight": 1.0}
            pipeline.set_constant_value("payload", payload)
            block = pipeline.add_block("mutator", 1)
            block.register_function(mutate_object_payload, ["seen"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("seen"), 9.0)
            self.assertEqual(pipeline.manual_values["payload"], {"weight": 1.0})
            first = pipeline.get_constant_value("payload")
            second = pipeline.get_constant_value("payload")
            self.assertIsNot(first, second)
            first["weight"] = 5.0
            self.assertEqual(pipeline.get_constant_value("payload"), {"weight": 1.0})

    def test_copy_false_constant_is_shared_with_execution(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("nocopy-use", {}, Path(temp_dir))
            payload = {"weight": 1.0}
            pipeline.set_constant_value("payload", payload, copy=False)
            block = pipeline.add_block("mutator", 1)
            block.register_function(mutate_object_payload, ["seen"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("seen"), 9.0)
            self.assertEqual(pipeline.manual_values["payload"], {"weight": 9.0})
            self.assertIs(pipeline.get_constant_value("payload"), payload)

    def test_copy_true_constant_aliases_arguments_within_invocation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("alias-use", {}, Path(temp_dir))
            pipeline.set_constant_value("payload", [1])
            block = pipeline.add_block("alias", 1)
            block.register_function(
                alias_constant_arguments,
                ["size"],
                param_mapping={"first": "payload", "second": "payload"},
            )
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("size"), 2)
            self.assertEqual(pipeline.get_constant_value("payload"), [1])

    def test_copy_true_constant_expression_and_gate_copies(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("expr-gate-copy", {}, Path(temp_dir))
            pipeline.set_constant_value("payload", [1])
            pipeline.set_gate_block(mutate_gate_constant)
            block = pipeline.add_block("expression", 1)
            block.register_expression(
                "result = payload.append(9) or len(payload)"
            )
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("result"), 2)
            self.assertEqual(pipeline.get_constant_value("payload"), [1])

    def test_copy_true_tuple_and_object_array_are_recursively_isolated(self) -> None:
        try:
            import numpy as np
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("numpy and pandas are required")
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("nested-copy", {}, Path(temp_dir))
            nested = ([1], [2])
            array = np.empty(2, dtype=object)
            array[0] = [3]
            array[1] = {"value": [4]}
            frame = pd.DataFrame({"items": [[5], [6]]})
            pipeline.set_constant_value("nested", nested)
            pipeline.set_constant_value("array", array)
            pipeline.set_constant_value("frame", frame)
            nested[0].append(9)
            array[0].append(9)
            frame.iloc[0, 0].append(9)
            self.assertEqual(pipeline.get_constant_value("nested"), ([1], [2]))
            self.assertEqual(pipeline.get_constant_value("array")[0], [3])
            self.assertEqual(pipeline.get_constant_value("array")[1], {"value": [4]})
            self.assertEqual(pipeline.get_constant_value("frame").iloc[0, 0], [5])

    def test_mutable_custom_copy_returning_self_raises(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("self-copy", {}, Path(temp_dir))
            with self.assertRaisesRegex(PersistenceError, "returned the original object"):
                pipeline.set_constant_value("value", SharedReturnCopy())

    def test_execution_copy_failure_raises_before_callable(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("exec-copy-fail", {}, Path(temp_dir))
            value = ToggleFailureCopy()
            ToggleFailureCopy.fail_on_copy = False
            pipeline.set_constant_value("payload", value)
            ToggleFailureCopy.fail_on_copy = True
            block = pipeline.add_block("block", 1)
            block.register_function(mutate_object_payload, ["seen"])
            try:
                with self.assertRaisesRegex(PersistenceError, "Cannot create an isolated copy"):
                    pipeline.run_all()
                self.assertNotIn("seen", pipeline.para_value_dict)
            finally:
                ToggleFailureCopy.fail_on_copy = False

    def test_child_copy_policy_override_resolves_value_and_policy_together(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", {}, tmp_path / "root")
            child = PipelineHandler("child", {}, tmp_path / "child")
            root.set_constant_value("data", [1])
            child.set_constant_value("data", [2], copy=False)
            block = child.add_block("mutator", 1)
            block.register_function(
                mutate_list_constant,
                ["size"],
                param_mapping={"payload": "data"},
            )
            root.add_child_pipeline(child, 1)
            root.run_all()
            self.assertEqual(child.get_value("size"), 2)
            self.assertEqual(child.manual_values["data"], [2, 9])
            self.assertEqual(root.manual_values["data"], [1])
            self.assertTrue(root._constant_copy_policies["data"])
            self.assertFalse(child._constant_copy_policies["data"])

    def test_parent_copy_true_constant_is_protected_in_child_execution(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            root = PipelineHandler("root", {}, tmp_path / "root")
            child = PipelineHandler("child", {}, tmp_path / "child")
            root.set_constant_value("data", [1])
            block = child.add_block("mutator", 1)
            block.register_function(
                mutate_list_constant,
                ["size"],
                param_mapping={"payload": "data"},
            )
            root.add_child_pipeline(child, 1)
            root.run_all()
            self.assertEqual(child.get_value("size"), 2)
            self.assertEqual(root.manual_values["data"], [1])
            self.assertEqual(root.get_constant_value("data"), [1])

    def test_copy_policy_round_trips_and_controls_execution_after_load(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("copy-flags", {}, tmp_path / "root")
            pipeline.set_constant_value("copied", {"weight": 1.0})
            pipeline.set_constant_value("shared", {"weight": 1.0}, copy=False)
            block = pipeline.add_block("mutator", 1)
            block.register_function(
                mutate_two_constant_payloads, ["copied_seen", "shared_seen"]
            )
            save_dir = tmp_path / "bundle"
            pipeline.save_pipeline(save_dir)
            loaded = PipelineHandler.load_pipeline(
                save_dir, forced_deleting=True, trust_project=True
            )
            self.assertTrue(loaded._constant_copy_policies["copied"])
            self.assertFalse(loaded._constant_copy_policies["shared"])
            loaded.run_all()
            self.assertEqual(loaded.manual_values["copied"], {"weight": 1.0})
            self.assertEqual(loaded.manual_values["shared"], {"weight": 9.0})

    def test_stateful_callable_copy_policy(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("callable-copy", {}, Path(temp_dir))

            def stateful(value: int) -> int:
                return value + 1

            stateful.marker = [1]
            with self.assertRaisesRegex(PersistenceError, "Cannot create an isolated copy"):
                pipeline.set_constant_value("callable_constant", stateful)
            pipeline.set_constant_value("callable_constant", stateful, copy=False)
            self.assertIs(pipeline.get_constant_value("callable_constant"), stateful)

    def test_copy_true_dask_collection_is_not_silently_shared(self) -> None:
        try:
            import dask.dataframe as dd
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("dask and pandas are required")
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("dask-copy", {}, Path(temp_dir))
            frame = dd.from_pandas(pd.DataFrame({"value": [1]}), npartitions=1)
            with self.assertRaisesRegex(PersistenceError, "Dask collections"):
                pipeline.set_constant_value("frame", frame)

    def test_copy_true_optuna_study_is_isolated_during_execution(self) -> None:
        try:
            import optuna
        except ImportError:
            self.skipTest("optuna is required")
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("study-copy", {}, Path(temp_dir))
            study = optuna.create_study(study_name="constant")
            study.optimize(lambda trial: trial.suggest_float("x", 0, 1), n_trials=1)
            pipeline.set_constant_value("study", study)
            block = pipeline.add_block("optimizer", 1)
            block.register_function(optimize_study_constant, ["trials"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("trials"), 2)
            self.assertEqual(len(pipeline.get_constant_value("study").trials), 1)

    def test_copy_true_torch_tensor_is_isolated_during_execution(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is required")
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("torch-copy", {}, Path(temp_dir))
            tensor = torch.tensor([1.0])
            pipeline.set_constant_value("tensor", tensor)
            block = pipeline.add_block("mutator", 1)
            block.register_function(mutate_tensor_constant, ["value"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("value"), 2.0)
            self.assertEqual(pipeline.get_constant_value("tensor").item(), 1.0)

    def test_set_value_deep_copies_mutable_object(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("sv", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(produce_json, ["blob"])
            pipeline.run_all()
            payload = {"weight": 1.0}
            pipeline.set_value("blob", payload)
            payload["weight"] = 2.5
            self.assertEqual(pipeline.get_value("blob")["weight"], 1.0)

    def test_update_value_keeps_disk_backing_when_producer_disk_backed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("uv", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(produce_json, ["blob"], save_to_disk=["blob"])
            pipeline.run_all()
            self.assertIsInstance(pipeline.para_value_dict["blob"], ArtifactRecord)
            pipeline.update_value("blob", {"current": 9})
            self.assertIsInstance(pipeline.para_value_dict["blob"], ArtifactRecord)
            self.assertEqual(pipeline.get_value("blob"), {"current": 9})

    def test_update_value_keeps_in_memory_when_producer_in_memory(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("uvmem", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(produce_json, ["blob"])
            pipeline.run_all()
            self.assertNotIsInstance(pipeline.para_value_dict["blob"], ArtifactRecord)
            pipeline.update_value("blob", {"current": 9})
            self.assertNotIsInstance(pipeline.para_value_dict["blob"], ArtifactRecord)

    def test_set_value_injects_disk_backed_when_declaring_block_disk_backed(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("inj", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(produce_json, ["blob"], save_to_disk=["blob"])
            pipeline.set_value("blob", {"current": 9})
            self.assertIsInstance(pipeline.para_value_dict["blob"], ArtifactRecord)
            self.assertEqual(pipeline.get_value("blob"), {"current": 9})

    def test_update_value_raises_when_disk_backed_and_unserializable(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("uv-fail", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(produce_json, ["blob"], save_to_disk=["blob"])
            pipeline.run_all()
            with self.assertRaises(PersistenceError):
                pipeline.update_value("blob", lambda x: x)

    def test_placeholder_constant_warns_on_load_verbose(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("ph", {}, tmp / "project")
            # A legacy constant can still be loaded as a placeholder.
            pipeline.manual_values["bad_const"] = build_unserializable_object()
            pipeline.para_value_dict["bad_const"] = pipeline.manual_values["bad_const"]
            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(
                tmp / "bundle", forced_deleting=True, verbose=True, trust_project=True
            )
            log_text = (tmp / "project" / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertIn("was saved as a placeholder", log_text)

    def test_placeholder_constant_silent_on_load_by_default(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("ph", {}, tmp / "project")
            pipeline.manual_values["bad_const"] = build_unserializable_object()
            pipeline.para_value_dict["bad_const"] = pipeline.manual_values["bad_const"]
            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(
                tmp / "bundle", forced_deleting=True, trust_project=True
            )
            log_text = (tmp / "project" / "metadata" / "pipeline.log").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("was saved as a placeholder", log_text)

    def test_placeholder_constant_raises_on_get(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("ph", {}, tmp / "project")
            pipeline.manual_values["bad_const"] = build_unserializable_object()
            pipeline.para_value_dict["bad_const"] = pipeline.manual_values["bad_const"]
            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)
            with self.assertRaises(ResolutionError):
                loaded.get_constant_value("bad_const")

    def test_placeholder_value_raises_when_resolved_as_function_input(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("ph", {}, tmp / "project")
            block = pipeline.add_block("b", 1)
            block.register_function(use_constant_input, ["out"], param_mapping={"x": "bad_const"})
            pipeline.manual_values["bad_const"] = build_unserializable_object()
            pipeline.para_value_dict["bad_const"] = pipeline.manual_values["bad_const"]
            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)
            with self.assertRaises(ResolutionError):
                loaded.run_block("b")

    def test_set_config_rejects_unpicklable_field(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("cfg", {}, Path(temp_dir))
            with self.assertRaises(RegistrationError):
                pipeline.set_configs({"bad": build_unserializable_object()})

    def test_update_config_rejects_unpicklable_field(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("cfg", {"good": 1}, Path(temp_dir))
            with self.assertRaises(RegistrationError):
                pipeline.update_configs({"good": build_unserializable_object()})

    def test_constructor_accepts_pure_dataclass_config(self) -> None:
        with TemporaryDirectory() as temp_dir:
            @dataclass
            class PipelineUserconfig:
                market_equity_quantile_lower_excluding: float = field(default=0.1)
            pipeline = PipelineHandler(
                "cfg", PipelineUserconfig(), Path(temp_dir)
            )
            self.assertIsInstance(pipeline.config, PipelineUserconfig)

    def test_constructor_rejects_dataclass_config_with_method(self) -> None:
        with TemporaryDirectory() as temp_dir:
            @dataclass
            class ImpureConfig:
                value: int = 1

                def helper(self) -> int:
                    return self.value

            with self.assertRaises(RegistrationError):
                PipelineHandler("cfg", ImpureConfig(), Path(temp_dir))

    def test_constructor_rejects_dataclass_config_with_property(self) -> None:
        with TemporaryDirectory() as temp_dir:
            @dataclass
            class PropertyConfig:
                value: int = 1

                @property
                def doubled(self) -> int:
                    return self.value * 2

            with self.assertRaises(RegistrationError):
                PipelineHandler("cfg", PropertyConfig(), Path(temp_dir))

    def test_constructor_accepts_dataclass_with_dunder_methods(self) -> None:
        with TemporaryDirectory() as temp_dir:
            @dataclass
            class DunderConfig:
                value: int = 1

                def __post_init__(self) -> None:
                    self.value = self.value or 1

            pipeline = PipelineHandler("cfg", DunderConfig(), Path(temp_dir))
            self.assertIsInstance(pipeline.config, DunderConfig)

    def test_constructor_rejects_non_dict_non_dataclass_config(self) -> None:

        with TemporaryDirectory() as temp_dir:
            class ArbitraryConfig:
                pass
            with self.assertRaises(RegistrationError):
                PipelineHandler("cfg", ArbitraryConfig(), Path(temp_dir))

    def test_constructor_rejects_simple_namespace_config(self) -> None:
        with TemporaryDirectory() as temp_dir:
            from types import SimpleNamespace
            with self.assertRaises(RegistrationError):
                PipelineHandler(
                    "cfg", SimpleNamespace(value=1), Path(temp_dir)
                )

    def test_constructor_rejects_unpicklable_config(self) -> None:

        with TemporaryDirectory() as temp_dir:
            with self.assertRaises(RegistrationError):
                PipelineHandler(
                    "cfg",
                    {"bad": build_unserializable_object()},
                    Path(temp_dir),
                )

    def test_set_constant_value_allows_unpicklable_with_copy_false(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("const", {}, Path(temp_dir))
            value = build_unserializable_object()
            pipeline.set_constant_value("bad", value, copy=False)
            self.assertIs(pipeline.get_constant_value("bad"), value)

    def test_set_constant_value_raises_on_visible_config_collision(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("cfg", {"cfg_name": 1}, Path(temp_dir))
            with self.assertRaises(RegistrationError):
                pipeline.set_constant_value("cfg_name", 2)

    def test_unmapped_input_matching_manual_value_warns(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp_path = Path(temp_dir)
            pipeline = PipelineHandler("cfg", {}, tmp_path)
            pipeline.set_constant_value("base", 5)
            block = pipeline.add_block("b", 1)
            block.register_function(produce_seed, ["out"])
            self.assertIn("unmapped input", (tmp_path / "metadata" / "pipeline.log").read_text(encoding="utf-8"))

    def test_negative_execution_priorities_are_rejected_before_mutation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("neg-priority", {}, tmp / "root")

            with self.assertRaisesRegex(RegistrationError, "non-negative"):
                root.add_block("negative", -1)
            self.assertNotIn("negative", root.nodes_by_name)

            with self.assertRaisesRegex(RegistrationError, "non-negative"):
                root.add_block("not_finite", float("nan"))
            self.assertNotIn("not_finite", root.nodes_by_name)

            with self.assertRaisesRegex(RegistrationError, "non-negative"):
                PipelineHandler("negative-root", {}, execution_priority=-1)

            child = PipelineHandler("child", {}, tmp / "child")
            with self.assertRaisesRegex(RegistrationError, "non-negative"):
                root.add_child_pipeline(child, -1)
            self.assertIsNone(child.parent_pipeline)
            self.assertNotIn("child", root.nodes_by_name)

            zero = root.add_block("zero", 0)
            self.assertIsNotNone(zero)
            self.assertEqual(zero.execution_priority, 0)

    def test_negative_atom_priority_is_rejected_without_side_effects(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("atom-negative", {}, tmp / "root")

            for execution_priority, block_priority in (
                (-1, 10),
                (1, -1),
                (1, float("nan")),
                (1, float("inf")),
            ):
                with self.subTest(
                    execution_priority=execution_priority,
                    block_priority=block_priority,
                ):
                    with self.assertRaisesRegex(RegistrationError, "non-negative"):
                        pipeline.create_atom_child_pipeline(
                            "atom_bad_priority",
                            execution_priority,
                            produce_seed,
                            output_variable_names="seed",
                            block_priority=block_priority,
                        )

                    self.assertNotIn("atom_bad_priority", pipeline.nodes_by_name)
                    self.assertFalse(
                        (tmp / "root" / "children" / "atom_bad_priority").exists()
                    )

    def test_failed_construction_cleans_generated_temporary_root(self) -> None:
        import mlpipelineholder.pipeline_holder as pipeline_holder_module

        created: list[Path] = []
        real_temporary_directory = pipeline_holder_module.TemporaryDirectory

        def recording_temporary_directory(
            *,
            suffix: str | None = None,
            prefix: str | None = None,
            dir: str | None = None,
            ignore_cleanup_errors: bool = False,
        ) -> TemporaryDirectory[str]:
            handle = real_temporary_directory(
                suffix=suffix,
                prefix=prefix,
                dir=dir,
                ignore_cleanup_errors=ignore_cleanup_errors,
            )
            created.append(Path(handle.name))
            return handle

        with patch.object(
            pipeline_holder_module,
            "TemporaryDirectory",
            recording_temporary_directory,
        ):
            with self.assertRaises(RegistrationError):
                PipelineHandler(
                    "temp-cleanup",
                    {"bad": build_unserializable_object()},
                )

        self.assertEqual(len(created), 1)
        self.assertFalse(created[0].exists())


class ReviewRegressionTests(unittest.TestCase):
    def test_tee_stdout_preserves_terminal_capabilities_and_captures_writelines(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("stdout", {}, Path(temp_dir))
            expected = (sys.stdout.isatty(), sys.stdout.encoding)
            pipeline.add_block("capture", 1).register_function(
                stdout_capabilities, ["terminal", "encoding"]
            )
            pipeline.run_all()
            self.assertEqual(
                (pipeline.get_value("terminal"), pipeline.get_value("encoding")), expected
            )
            self.assertIn("captured line", pipeline.logger.log_file_path.read_text())

    def test_array_config_gate_returns_error_verdict(self) -> None:
        import numpy as np

        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler(
                "array-gate", {"flag": np.array([1, 2, 3])}, Path(temp_dir)
            )
            gate = pipeline.add_gate_block("flag", expected_value=0)
            verdict, message = pipeline._evaluate_gate_level(pipeline, gate)
            self.assertEqual(verdict, "error")
            assert message is not None
            self.assertIn("ValueError", message)

    def test_set_value_invalidates_consumers_unless_cascade_is_forbidden(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("manual-update", DemoConfig(base=2, factor=2), Path(temp_dir))
            pipeline.add_block("prepare", 1).register_function(produce_seed, ["seed"])
            pipeline.add_block("final", 2).register_function(multiply, ["scaled_total"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("scaled_total"), 6)

            pipeline.set_value("seed", 10)
            self.assertEqual(pipeline.get_value("seed"), 10)
            self.assertFalse(pipeline.has_visible_output("scaled_total"))

            pipeline.run_block("final")
            self.assertEqual(pipeline.get_value("scaled_total"), 20)
            pipeline.forbid_invalidate_objects()
            pipeline.set_value("seed", 7)
            self.assertEqual(pipeline.get_value("scaled_total"), 20)
            pipeline.allow_invalidate_objects()
            pipeline.set_value("seed", 8)
            self.assertFalse(pipeline.has_visible_output("scaled_total"))

    def test_set_value_invalidates_from_first_consumer_not_intermediate_node(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("root", DemoConfig(base=2), Path(temp_dir))
            pipeline.add_block("source", 1).register_function(produce_seed, ["seed"])
            pipeline.add_block("mid", 2).register_function(produce_seed, ["other"])
            pipeline.add_block("consumer", 3).register_expression("doubled = seed * 2")
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("doubled"), 6)
            self.assertEqual(pipeline.get_value("other"), 3)

            pipeline.set_value("seed", 10)

            self.assertEqual(pipeline.get_value("seed"), 10)
            self.assertFalse(pipeline.has_visible_output("doubled"))
            self.assertTrue(pipeline.has_visible_output("other"))

    def test_child_value_update_invalidates_ancestor_consumer(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp / "root")
            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("prepare", 1).register_expression("seed = base + 1")
            root.add_child_pipeline(child, 1)
            root.add_block("final", 2).register_expression("result = seed * 2")
            root.run_all()
            self.assertEqual(root.get_value("result"), 6)

            child.set_value("seed", 10)
            self.assertEqual(root.get_value("seed"), 10)
            self.assertFalse(root.has_visible_output("result"))

    def test_failed_forced_child_attach_preserves_replaced_block_and_child(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp / "parent")
            old = parent.add_block("old", 1)
            old.register_function(produce_seed, ["out1"])
            parent.run_all()

            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("inner", 1).register_expression("base = 1")
            with self.assertRaisesRegex(RegistrationError, "Output names conflict"):
                parent.add_child_pipeline(child, 1, registration_name="old", forced=True)

            self.assertIs(parent.get_block("old"), old)
            self.assertEqual(parent.get_value("out1"), 3)
            self.assertEqual(child.registration_name, "child")
            self.assertIsNone(child.parent_pipeline)
            self.assertTrue(child.project_root.exists())

    def test_failed_reattachment_keeps_old_parent_and_destination_intact(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            old_parent = PipelineHandler("old-parent", {}, tmp / "old-parent")
            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("inner", 1).register_expression("base = 1")
            old_parent.add_child_pipeline(child, 1)
            old_parent.run_all()
            original_root = child.project_root

            destination = PipelineHandler("destination", DemoConfig(base=2), tmp / "destination")
            previous = destination.add_block("old", 1)
            previous.register_function(produce_seed, ["out1"])
            destination.run_all()

            with self.assertRaisesRegex(RegistrationError, "Output names conflict"):
                destination.add_child_pipeline(child, 1, registration_name="old", forced=True)

            self.assertIs(child.parent_pipeline, old_parent)
            self.assertIs(old_parent.get_child_pipeline("child"), child)
            self.assertEqual(old_parent.get_value("base"), 1)
            self.assertEqual(child.registration_name, "child")
            self.assertEqual(child.project_root, original_root)
            self.assertIs(destination.get_block("old"), previous)
            self.assertEqual(destination.get_value("out1"), 3)

    def test_reattaching_child_from_descendant_parent_to_root_succeeds(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("root", DemoConfig(base=2), tmp / "root")
            middle = PipelineHandler("middle", DemoConfig(base=2), tmp / "middle")
            root.add_child_pipeline(middle, 2)
            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_seed, ["child_out"])
            middle.add_child_pipeline(child, 1)
            middle.run_all()
            self.assertEqual(child.get_value("child_out"), 3)

            root.add_child_pipeline(child, 3, forced=True)

            self.assertIs(child.parent_pipeline, root)
            self.assertFalse((root.project_root / "children" / "middle" / "children" / "child").exists())
            self.assertTrue((root.project_root / "children" / "child").exists())

    def test_renamed_reattachment_removes_original_parent_name_index(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            old_parent = PipelineHandler("old-parent", {}, tmp / "old-parent")
            child = PipelineHandler("child", {}, tmp / "child")
            old_parent.add_child_pipeline(child, 1)
            destination = PipelineHandler("destination", {}, tmp / "destination")

            destination.add_child_pipeline(child, 2, registration_name="renamed")

            self.assertNotIn("child", old_parent.nodes_by_name)
            self.assertNotIn(child, old_parent.nodes)
            self.assertIs(destination.get_child_pipeline("renamed"), child)
            self.assertTrue((destination.project_root / "children" / "renamed").exists())

    def test_renaming_child_under_same_parent_is_rejected_without_mutation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = PipelineHandler("parent", DemoConfig(base=2), tmp / "parent")
            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("producer", 1).register_function(produce_seed, ["seed"])
            parent.add_child_pipeline(child, 1)
            parent.run_all()
            original_root = child.project_root

            with self.assertRaisesRegex(RegistrationError, "cannot be renamed"):
                parent.add_child_pipeline(child, 2, registration_name="renamed", forced=True)

            self.assertEqual(parent.nodes, [child])
            self.assertEqual(list(parent.nodes_by_name), ["child"])
            self.assertIs(parent.get_child_pipeline("child"), child)
            self.assertEqual(child.registration_name, "child")
            self.assertEqual(child.project_root, original_root)
            self.assertEqual(parent.get_value("seed"), 3)

    def test_reattachment_removes_old_parent_outputs_and_consumers(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            old_parent = PipelineHandler("old-parent", DemoConfig(base=2), tmp / "old-parent")
            child = PipelineHandler("child", {}, tmp / "child")
            child.add_block("producer", 1).register_function(
                produce_seed, ["seed"], save_to_disk=["seed"]
            )
            old_parent.add_child_pipeline(child, 1)
            old_parent.add_block("consumer", 2).register_expression(
                "derived = seed * 2", save_to_disk=True
            )
            old_parent.run_all()
            self.assertEqual(old_parent.get_value("derived"), 6)
            destination = PipelineHandler("destination", DemoConfig(base=2), tmp / "destination")

            destination.add_child_pipeline(child, 1, registration_name="renamed")

            self.assertNotIn("child", old_parent.producer_outputs)
            self.assertFalse(old_parent.has_visible_output("seed"))
            self.assertFalse(old_parent.has_visible_output("derived"))
            self.assertEqual(destination.get_value("seed"), 3)
            self.assertTrue(Path(child.producer_outputs["producer"]["seed"].file_path).exists())

    def test_memory_only_invalidation_skips_artifact_reference_scan(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("memory-only", DemoConfig(base=2), Path(temp_dir))
            pipeline.add_block("prepare", 1).register_function(produce_seed, ["seed"])
            pipeline.run_all()
            self.assertTrue(pipeline.has_visible_output("seed"))

            with patch.object(
                pipeline,
                "_collect_referenced_artifact_paths",
                side_effect=AssertionError("No artifact candidates need a tree scan"),
            ):
                pipeline.remove_block("prepare")
                pipeline._delete_artifacts_from_outputs({})

            self.assertFalse(pipeline.has_visible_output("seed"))

    def test_forged_artifact_record_outside_root_is_not_deleted(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("forge", {}, tmp / "project")
            outside = tmp / "outside.pkl"
            outside.write_bytes(b"important")

            forged = ArtifactRecord(
                variable_name="x",
                serializer="pickle",
                file_path=str(outside),
                produced_by_block="b",
                produced_by_function="f",
                run_id="r",
            )
            pipeline._delete_artifacts_from_outputs({"x": forged})

            self.assertTrue(outside.exists())

    def test_replaced_artifact_keeps_sibling_reference_alive(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            parent = PipelineHandler("parent", {}, tmp / "parent")
            producer = PipelineHandler("producer", {}, tmp / "producer")
            producer.set_constant_value("blob", {"old": 1}, to_disk=True)
            parent.add_child_pipeline(producer, 1)
            consumer = PipelineHandler("consumer", {}, tmp / "consumer")
            parent.add_child_pipeline(consumer, 2)
            previous = producer.manual_values["blob"]
            consumer.set_constant_value("shared", previous)

            producer.set_constant_value("blob", {"new": 2}, to_disk=True)

            self.assertTrue(Path(previous.file_path).exists())
            self.assertEqual(consumer.get_constant_value("shared"), {"old": 1})

    def test_replaced_artifact_keeps_equivalent_path_reference_alive(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("aliases", {}, tmp / "project")
            pipeline.set_constant_value("source", {"old": 1}, to_disk=True)
            previous = pipeline.manual_values["source"]
            previous_path = Path(previous.file_path)
            equivalent_path = (
                previous_path.parent
                / ".."
                / previous_path.parent.name
                / previous_path.name
            )
            pipeline.set_constant_value(
                "alias",
                ArtifactRecord(
                    variable_name="alias",
                    serializer=previous.serializer,
                    file_path=str(equivalent_path),
                    produced_by_block=previous.produced_by_block,
                    produced_by_function=previous.produced_by_function,
                    run_id=previous.run_id,
                ),
            )

            pipeline.set_constant_value("source", {"new": 2}, to_disk=True)

            self.assertTrue(previous_path.exists())
            self.assertEqual(pipeline.get_constant_value("alias"), {"old": 1})

    def test_get_value_returns_none_when_descendant_output_is_none(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("root", {}, tmp / "root")
            child = PipelineHandler("child", {}, tmp / "child")
            block = child.add_block("producer", 1)
            block.register_function(produce_none, ["out"])
            root.add_child_pipeline(child, 1)
            child.producer_outputs["producer"] = {"out": None}
            child._rebuild_visible_state({})

            self.assertIsNone(root.get_value("out"))

    def test_nested_dataclass_config_field_keeps_identity(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler(
                "nested-cfg",
                NestedOuterConfig(inner=NestedInnerConfig(x=5)),
                tmp / "project",
            )

            inner = pipeline.get_config_value("inner")
            self.assertIsInstance(inner, NestedInnerConfig)
            self.assertEqual(inner.x, 5)

            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)

            self.assertIsInstance(loaded.config.inner, NestedInnerConfig)
            self.assertEqual(loaded.config.inner.x, 5)
            loaded_inner = loaded.get_config_value("inner")
            self.assertIsInstance(loaded_inner, NestedInnerConfig)
            self.assertEqual(loaded_inner.x, 5)

    def test_static_method_registration_round_trips(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("static-method", {"x": 5}, tmp / "project")
            block = pipeline.add_block("calc", 1)
            block.register_function(StaticMethodContainer.static_times_two, ["out"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("out"), 10)

            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)

            self.assertEqual(loaded.get_value("out"), 10)

    def test_classmethod_registration_round_trips(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("class-method", {"x": 5}, tmp / "project")
            block = pipeline.add_block("calc", 1)
            block.register_function(StaticMethodContainer.class_times_three, ["out"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("out"), 15)

            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)

            self.assertEqual(loaded.get_value("out"), 15)

    def test_nested_class_method_registration_round_trips(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("nested-method", {"x": 5}, tmp / "project")
            block = pipeline.add_block("calc", 1)
            block.register_function(
                StaticMethodContainer.Nested.nested_plus_one,
                ["out"],
            )
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("out"), 6)

            pipeline.save_pipeline(tmp / "bundle")
            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)

            self.assertEqual(loaded.get_value("out"), 6)

    def test_loaded_child_pipeline_keeps_previous_result_history(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            child = PipelineHandler("child", {}, tmp / "child_root")
            block = child.add_block("setup", 1)
            block.register_function(child_result_step, ["child_out"])
            child.run_all()

            parent = PipelineHandler("parent", {}, tmp / "parent_root")
            parent.add_child_pipeline(child, 1)
            parent.save_pipeline(tmp / "bundle")

            loaded = PipelineHandler.load_pipeline(tmp / "bundle", forced_deleting=True, trust_project=True)
            loaded_child = loaded.get_child_pipeline("child")
            history = loaded_child.get_result_history()

            self.assertTrue(any("child-result-42" in entry for entry in history))

    def test_changed_args_helper_invalidates_consuming_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("helper-args", {}, tmp / "project")
            pipeline.set_constant_value("head_a", "a")
            pipeline.set_constant_value("head_b", "b")
            block = pipeline.add_block("b", 1)
            assert block is not None
            block.register_args("items", ["head_a"])
            registration = block.register_function(
                helper_args_join,
                ["out"],
                var_pos_name="items",
            )
            block.register_function(produce_tuple, ["unrelated"])
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("out"), "a")
            self.assertEqual(pipeline.get_value("unrelated"), (1, 2))

            block.register_args("items", ["head_b"], forced=True)
            self.assertNotIn("out", pipeline.para_value_dict)
            self.assertEqual(pipeline.get_value("unrelated"), (1, 2))

            pipeline.run_block("b")
            self.assertEqual(pipeline.get_value("out"), "b")

            repeated = block.register_function(
                helper_args_join,
                ["out"],
                var_pos_name="items",
                forced=True,
            )
            self.assertIs(repeated, registration)
            self.assertEqual(pipeline.get_value("out"), "b")

    def test_changed_kwargs_helper_invalidates_consuming_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHandler("helper-kwargs", {}, tmp / "project")
            pipeline.set_constant_value("tail_a", "z")
            pipeline.set_constant_value("tail_b", "y")
            block = pipeline.add_block("b", 1)
            assert block is not None
            block.register_kwargs("extra", {"suffix": "tail_a"})
            registration = block.register_function(
                helper_kwargs_only,
                ["out"],
                var_kw_name="extra",
            )
            pipeline.run_all()
            self.assertEqual(pipeline.get_value("out"), "z")

            block.register_kwargs("extra", {"suffix": "tail_b"}, forced=True)
            self.assertNotIn("out", pipeline.para_value_dict)

            pipeline.run_block("b")
            self.assertEqual(pipeline.get_value("out"), "y")

            repeated = block.register_function(
                helper_kwargs_only,
                ["out"],
                var_kw_name="extra",
                forced=True,
            )
            self.assertIs(repeated, registration)
            self.assertEqual(pipeline.get_value("out"), "y")

    def test_unused_args_helper_preserves_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("unused-args", {}, Path(temp_dir) / "project")
            block = pipeline.add_block("b", 1)
            assert block is not None
            block.register_function(produce_tuple, ["out"])
            pipeline.run_all()

            block.register_args("unused", [])

            self.assertEqual(pipeline.get_value("out"), (1, 2))

    def test_unused_kwargs_helper_preserves_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHandler("unused-kwargs", {}, Path(temp_dir) / "project")
            block = pipeline.add_block("b", 1)
            assert block is not None
            block.register_function(produce_tuple, ["out"])
            pipeline.run_all()

            block.register_kwargs("unused", {})

            self.assertEqual(pipeline.get_value("out"), (1, 2))

    def test_visible_outputs_before_priority_respects_explicit_empty_upstream(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHandler("root", {"base": 2}, tmp / "root")
            setup = root.add_block("setup", 1)
            setup.register_function(produce_seed, ["seed"])
            root.run_all()

            child = PipelineHandler("child", {}, tmp / "child")
            root.add_child_pipeline(child, 2)

            self.assertNotIn("seed", child._visible_outputs_before_priority(None, {}))
            self.assertIn("seed", child._visible_outputs_before_priority(None))
