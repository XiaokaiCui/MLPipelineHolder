from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlpipelineholder import PersistenceError, PipelineHolder, ResolutionError


def prepare_data(raw_data: int, threshold: float = 0.5) -> int:
    return raw_data * 2


def forecast(data: int, model: int) -> tuple[int, float]:
    return data + model, model / 10


def consume(seed: int) -> int:
    return seed + 1


def consume_items(items: list[int]) -> int:
    items.append(2)
    return len(items)


def missing_input(unavailable: int) -> int:
    raise AssertionError("Input inspection must not invoke the function")


def ignored_output() -> int:
    return 7


def mutable_output() -> list[int]:
    return [1]


def falsey_outputs() -> tuple[None, bool, int]:
    return None, False, 0


def variadic_input(seed: int, *extras: int, **named: int) -> int:
    return seed + sum(extras) + sum(named.values())


class NodeIODictTests(unittest.TestCase):
    @staticmethod
    def _pipeline(path: Path) -> PipelineHolder:
        pipeline = PipelineHolder(
            "root", {"raw_data": 2, "processed_data": 5, "trained_model": 3}, path
        )
        block = pipeline.add_block("node_e", 1)
        block.register_function(prepare_data, ["prepared_data"])
        block.register_function(
            forecast,
            ["prediction", "confidence"],
            param_mapping={"data": "processed_data", "model": "trained_model"},
        )
        return pipeline

    def test_multi_function_inputs_use_original_names_and_outputs_are_grouped(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = self._pipeline(Path(tmp))
            self.assertEqual(
                pipeline.get_node_inputs("node_e"),
                {
                    "prepare_data": {"raw_data": 2, "threshold": 0.5},
                    "forecast": {"data": 5, "model": 3},
                },
            )
            self.assertEqual(
                pipeline.get_node_outputs("node_e"),
                {"prepare_data": {}, "forecast": {}},
            )
            pipeline.run_all()
            self.assertEqual(
                pipeline.get_node_outputs("node_e"),
                {
                    "prepare_data": {"prepared_data": 4},
                    "forecast": {"prediction": 8, "confidence": 0.3},
                },
            )
            pipeline.set_config("trained_model", 7)
            self.assertEqual(pipeline.get_node_inputs("node_e")["forecast"]["model"], 7)

    def test_nested_path_selects_owning_pipeline_once(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"seed": 3}, Path(tmp) / "root")
            child = PipelineHolder("pipeline_1", {}, Path(tmp) / "child")
            nested = PipelineHolder("pipeline_2", {}, Path(tmp) / "nested")
            block = nested.add_block("node_e", 1)
            block.register_function(consume, ["first"])
            block.register_function(ignored_output, ["second"])
            child.add_child_pipeline(nested, 1)
            root.add_child_pipeline(child, 1)
            root.run_all()

            path = ("pipeline_1", "pipeline_2", "node_e")
            with patch.object(root, "_resolve_target_path", wraps=root._resolve_target_path) as resolve:
                self.assertEqual(
                    root.get_node_outputs(*path),
                    {"consume": {"first": 4}, "ignored_output": {"second": 7}},
                )
                self.assertEqual(resolve.call_count, 1)
            with patch.object(root, "_resolve_target_path", wraps=root._resolve_target_path) as resolve:
                self.assertEqual(
                    root.get_node_inputs(*path),
                    {"consume": {"seed": 3}, "ignored_output": {}},
                )
                self.assertEqual(resolve.call_count, 1)

    def test_filtered_function_and_overrides_keep_nested_shape(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = self._pipeline(Path(tmp))
            self.assertEqual(
                pipeline.get_node_inputs(
                    "node_e", function_name="forecast", overrides={"model": 10}
                ),
                {"forecast": {"data": 5, "model": 10}},
            )
            self.assertEqual(
                pipeline.get_node_inputs("node_e", overrides={}),
                {
                    "prepare_data": {"raw_data": 2, "threshold": 0.5},
                    "forecast": {"data": 5, "model": 3},
                },
            )
            with self.assertRaisesRegex(ResolutionError, "function_name"):
                pipeline.get_node_inputs("node_e", overrides={"model": 10})
            with self.assertRaisesRegex(ResolutionError, "Unknown inspection override"):
                pipeline.get_node_inputs(
                    "node_e", function_name="forecast", overrides={"unknown": 10}
                )
            pipeline.run_all()
            self.assertEqual(
                pipeline.get_node_outputs("node_e", function_name="forecast"),
                {"forecast": {"prediction": 8, "confidence": 0.3}},
            )

    def test_unavailable_function_inputs_raise_without_executing_other_functions(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {"seed": 2}, Path(tmp))
            block = pipeline.add_block("node_e", 1)
            block.register_function(consume, ["first"])
            block.register_function(missing_input, ["second"])
            with self.assertRaisesRegex(
                ResolutionError, "missing_input.*root/node_e.*unavailable"
            ):
                pipeline.get_node_inputs("node_e")
            self.assertEqual(pipeline.producer_outputs, {})
            self.assertEqual(
                pipeline.get_node_inputs("node_e", function_name="consume"),
                {"consume": {"seed": 2}},
            )

    def test_inspection_after_execution_preserves_each_functions_visibility(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = self._pipeline(Path(tmp))
            block = pipeline.nodes_by_name["node_e"]
            pipeline.run_all()
            for name in ("prepare_data", "forecast"):
                with self.subTest(function=name):
                    expected = block.inspect(function_name=name, resolve_only=True)
                    self.assertEqual(
                        pipeline.get_node_inputs("node_e", function_name=name),
                        {name: expected.arguments},
                    )

    def test_variadic_inputs_keep_original_parameter_names(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder(
                "root", {"seed": 1, "first": 2, "second": 3, "bonus": 4}, Path(tmp)
            )
            block = pipeline.add_block("node_e", 1)
            block.register_args("selected_args", ["first", "second"])
            block.register_kwargs("selected_kwargs", {"extra": "bonus"})
            block.register_function(
                variadic_input, ["value"],
                var_pos_name="selected_args", var_kw_name="selected_kwargs",
            )
            self.assertEqual(
                pipeline.get_node_inputs("node_e"),
                {"variadic_input": {"seed": 1, "extras": (2, 3), "named": {"extra": 4}}},
            )

    def test_falsey_missing_discard_and_live_mutable_outputs(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            block = pipeline.add_block("node_e", 1)
            block.register_function(falsey_outputs, ["nullable", "flag", "zero"])
            block.register_function(mutable_output, ["items"])
            block.register_function(ignored_output, ["_"])
            pipeline.run_all()
            outputs = pipeline.get_node_outputs("node_e")
            self.assertEqual(
                outputs,
                {
                    "falsey_outputs": {"nullable": None, "flag": False, "zero": 0},
                    "mutable_output": {"items": [1]},
                    "ignored_output": {},
                },
            )
            self.assertIs(outputs["mutable_output"]["items"], pipeline.get_node_output("node_e", "items"))
            outputs["mutable_output"]["items"].append(2)
            self.assertEqual(pipeline.get_node_output("node_e", "items"), [1, 2])
            pipeline.producer_outputs["node_e"].pop("zero")
            self.assertNotIn("zero", pipeline.get_node_outputs("node_e")["falsey_outputs"])

    def test_expression_and_standard_atom(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {"seed": 3}, Path(tmp) / "root")
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.add_block("expression", 1).register_expression("result = seed + 2")
            root.add_child_pipeline(child, 1)
            root.create_atom_child_pipeline(
                "atom", 2, consume, output_variable_names=["atom_value"]
            )
            root.run_all()
            self.assertEqual(
                root.get_node_inputs("child", "expression"),
                {"expression": {"seed": 3}},
            )
            self.assertEqual(
                root.get_node_outputs("child", "expression"),
                {"expression": {"result": 5}},
            )
            self.assertEqual(root.get_node_inputs("atom"), {"consume": {"seed": 3}})
            self.assertEqual(root.get_node_outputs("atom"), {"consume": {"atom_value": 4}})

    def test_shared_constant_inspection_does_not_mark_execution_access(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            original = [1]
            pipeline.set_constant_value("items", original, copy=False)
            pipeline.add_block("node_e", 1).register_function(consume_items, ["size"])
            inputs = pipeline.get_node_inputs("node_e")
            self.assertIs(inputs["consume_items"]["items"], original)
            self.assertEqual(pipeline._pending_shared_constant_accesses, set())
            protected = pipeline.get_node_inputs("node_e", allow_mutable_objects=False)
            self.assertIsNot(protected["consume_items"]["items"], original)
            self.assertEqual(pipeline._pending_shared_constant_accesses, set())

    def test_collisions_unknown_names_and_empty_selection(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = self._pipeline(Path(tmp))
            with self.assertRaisesRegex(ValueError, "path component"):
                pipeline.get_node_outputs()
            with self.assertRaisesRegex(ValueError, "path component"):
                pipeline.get_node_inputs()
            with self.assertRaisesRegex(ResolutionError, "no function named"):
                pipeline.get_node_outputs("node_e", function_name="missing")

            pipeline.run_all()
            block = pipeline.nodes_by_name["node_e"]
            block.functions.append(block.functions[0])
            with self.assertRaisesRegex(ResolutionError, "multiple registrations"):
                pipeline.get_node_inputs("node_e")
            with self.assertRaisesRegex(ResolutionError, "multiple registrations"):
                pipeline.get_node_outputs("node_e")
            self.assertEqual(
                pipeline.get_node_outputs("node_e", function_name="forecast"),
                {"forecast": {"prediction": 8, "confidence": 0.3}},
            )
            self.assertEqual(
                pipeline.get_node_inputs("node_e", function_name="forecast"),
                {"forecast": {"data": 5, "model": 3}},
            )

    def test_ambiguous_output_ownership_raises_before_materialization(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = self._pipeline(Path(tmp))
            pipeline.run_all()
            block = pipeline.nodes_by_name["node_e"]
            block.functions[0].output_names = ["prediction"]
            with patch.object(pipeline, "_materialize_stored_value") as materialize:
                with self.assertRaisesRegex(ResolutionError, "multiple functions"):
                    pipeline.get_node_outputs("node_e", function_name="forecast")
                materialize.assert_not_called()

    def test_filtered_outputs_skip_unselected_artifact(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            block = pipeline.add_block("node_e", 1)
            block.register_function(ignored_output, ["first"], save_to_disk=["first"])
            block.register_function(mutable_output, ["items"])
            pipeline.run_all()
            with patch.object(
                pipeline.artifact_store, "load", wraps=pipeline.artifact_store.load
            ) as load:
                result = pipeline.get_node_outputs("node_e", function_name="mutable_output")
                self.assertEqual(result, {"mutable_output": {"items": [1]}})
                load.assert_not_called()
            self.assertEqual(pipeline.get_node_outputs("node_e")["ignored_output"], {"first": 7})

    def test_present_broken_artifact_raises_instead_of_being_omitted(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            block = pipeline.add_block("node_e", 1)
            block.register_function(ignored_output, ["first"], save_to_disk=["first"])
            pipeline.run_all()
            artifact = pipeline.producer_outputs["node_e"]["first"]
            Path(artifact.file_path).unlink()
            with self.assertRaises(PersistenceError):
                pipeline.get_node_outputs("node_e")

    def test_no_registered_functions_and_invalid_child_target(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("empty", 1)
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            root.add_child_pipeline(child, 2)
            self.assertEqual(root.get_node_outputs("empty"), {})
            self.assertEqual(root.get_node_inputs("empty"), {})
            with self.assertRaisesRegex(ResolutionError, "ordinary child pipeline"):
                root.get_node_outputs("child")
            with self.assertRaisesRegex(ResolutionError, "ordinary child pipeline"):
                root.get_node_inputs("child")


if __name__ == "__main__":
    unittest.main()
