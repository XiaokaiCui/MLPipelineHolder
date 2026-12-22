from __future__ import annotations

import functools
import math
from datetime import datetime, timedelta, tzinfo
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mlpipelineholder import PersistenceError, PipelineHolder, ResolutionError
from mlpipelineholder.state.visibility import VisibilityMixin


class MutableLabel:
    def __init__(self) -> None:
        self.history: list[int] = []

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other: object) -> bool:
        return self is other


def mutate_items_length(values: list[int]) -> int:
    values.append(3)
    return len(values)


class MutableInt(int):
    pass


class MutableString(str):
    pass


def return_length(value):
    return len(value)


def return_item(value):
    return value


def same_identity(first, second):
    return first is second


def produce_one() -> int:
    return 1


def read_value(value: int) -> int:
    return value


class Setting(Enum):
    ITEMS = [1, 2]


class SharedReturnCopy:
    def __deepcopy__(self, memo):
        return self


class MutableTimezone(tzinfo):
    def __init__(self) -> None:
        self.offset = [timedelta(0)]

    def utcoffset(self, dt):
        return self.offset[0]

    def dst(self, dt):
        return timedelta(0)

    def tzname(self, dt):
        return "mutable"


class CallableCarrier:
    def __init__(self, value: int) -> None:
        self.value = value

    def __call__(self) -> int:
        return self.value


class MutatingEquality:
    def __init__(self) -> None:
        self.calls = 0

    def __eq__(self, other):
        self.calls += 1
        return True


class RaisingEquality:
    def __eq__(self, other):
        raise RuntimeError("comparison failed")


class ConstantIsolationFixTests(unittest.TestCase):
    def test_builtin_bound_methods_isolate_mutable_owner(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            items = [1, 2]
            pipeline.set_constant_value("append_item", items.append)
            append_item = pipeline.get_constant_value("append_item")
            append_item(3)
            self.assertEqual(items, [1, 2])
            self.assertEqual(pipeline.manual_values["append_item"].__self__, [1, 2])

            mapping = {"a": 1}
            pipeline.set_constant_value("update_mapping", mapping.update)
            update_mapping = pipeline.get_constant_value("update_mapping")
            update_mapping({"b": 2})
            self.assertEqual(mapping, {"a": 1})

            numbers = {1, 2}
            pipeline.set_constant_value("add_number", numbers.add)
            add_number = pipeline.get_constant_value("add_number")
            add_number(3)
            self.assertEqual(numbers, {1, 2})

    def test_module_bound_builtins_remain_reusable(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            pipeline.set_constant_value("length", len)
            pipeline.set_constant_value("sqrt", math.sqrt)
            self.assertIs(pipeline.get_constant_value("length"), len)
            self.assertIs(pipeline.get_constant_value("sqrt"), math.sqrt)

    def test_partial_preserves_aliases_and_attributes(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            items = [1, 2]
            func = functools.partial(lambda a, b: a is b, items, items)
            setattr(func, "description", "comparison")
            setattr(func, "metadata", {"version": 1})
            pipeline.set_constant_value("func", func)
            isolated = pipeline.get_constant_value("func")
            self.assertTrue(isolated())
            self.assertEqual(getattr(isolated, "description"), "comparison")
            self.assertEqual(getattr(isolated, "metadata"), {"version": 1})
            self.assertIs(isolated.args[0], isolated.args[1])
            self.assertIsNot(isolated.args[0], items)
            isolated.args[0].append(3)
            self.assertEqual(items, [1, 2])

    def test_partial_with_bound_builtin_isolates_owner(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            items = [1]
            func = functools.partial(items.append)
            pipeline.set_constant_value("func", func)
            isolated = pipeline.get_constant_value("func")
            isolated(2)
            self.assertEqual(items, [1])

    def test_closure_callables_are_rejected_for_copy_true(self) -> None:
        def create_counter():
            count = 0

            def increment():
                nonlocal count
                count += 1
                return count

            return increment

        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            counter = create_counter()
            with self.assertRaisesRegex(PersistenceError, "closure state"):
                pipeline.set_constant_value("counter", counter)
            pipeline.set_constant_value("counter", counter, copy=False)
            self.assertIs(pipeline.get_constant_value("counter"), counter)

    def test_nested_pandas_and_metadata_share_memo(self) -> None:
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            items = [1, 2]
            frame = pd.DataFrame({"items": [items]})
            frame.attrs["items"] = items
            pipeline.set_constant_value("payload", {"frame": frame, "items": items})
            isolated = pipeline.get_constant_value("payload")
            self.assertIs(isolated["frame"].attrs["items"], isolated["items"])
            self.assertIs(isolated["frame"].iat[0, 0], isolated["items"])
            isolated["items"].append(3)
            stored = pipeline.manual_values["payload"]
            self.assertEqual(stored["items"], [1, 2])
            self.assertEqual(stored["frame"].iat[0, 0], [1, 2])
            self.assertEqual(stored["frame"].attrs["items"], [1, 2])

    def test_structured_object_array_is_recursively_isolated(self) -> None:
        try:
            import numpy as np
        except ModuleNotFoundError:
            self.skipTest("numpy is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            values = np.empty(2, dtype=[("items", object), ("number", "f8")])
            values["items"][0] = [1]
            values["items"][1] = {"value": [2]}
            values["number"] = [1.0, 2.0]
            pipeline.set_constant_value("values", values)
            isolated = pipeline.get_constant_value("values")
            isolated["items"][0].append(3)
            isolated["items"][1]["value"].append(4)
            stored = pipeline.manual_values["values"]
            self.assertEqual(stored["items"][0], [1])
            self.assertEqual(stored["items"][1], {"value": [2]})

    def test_slice_mutable_components_are_isolated(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            start = [1]
            pipeline.set_constant_value("part", slice(start, None))
            isolated = pipeline.get_constant_value("part")
            self.assertIsNot(isolated.start, start)
            isolated.start.append(2)
            self.assertEqual(start, [1])

    def test_enum_uses_documented_shared_template_policy(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            pipeline.set_constant_value("setting", Setting.ITEMS)
            self.assertIs(pipeline.get_constant_value("setting"), Setting.ITEMS)

    def test_datetime_with_mutable_tzinfo_is_isolated(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            tz = MutableTimezone()
            value = datetime(2024, 1, 1, tzinfo=tz)
            pipeline.set_constant_value("value", value)
            isolated = pipeline.get_constant_value("value")
            self.assertIsNot(isolated.tzinfo, tz)
            isolated.tzinfo.offset[0] = timedelta(hours=1)
            self.assertEqual(tz.offset[0], timedelta(0))

    def test_nested_identity_returning_copy_and_tuple_cycle_raise(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            with self.assertRaisesRegex(PersistenceError, "returned the original object"):
                pipeline.set_constant_value("payload", {"nested": SharedReturnCopy()})
            cycle: list[object] = []
            cycle.append(cycle)
            pipeline.set_constant_value("cycle", cycle)
            isolated = pipeline.get_constant_value("cycle")
            self.assertIs(isolated[0], isolated)
            self.assertIsNot(isolated, cycle)

            cyclic_list: list[object] = []
            cyclic_tuple = (cyclic_list,)
            cyclic_list.append(cyclic_tuple)
            with self.assertRaisesRegex(PersistenceError, "cyclic tuple"):
                pipeline.set_constant_value("tuple_cycle", cyclic_tuple)

    def test_class_object_nested_in_container_remains_supported(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            pipeline.set_constant_value("fields", [("score", float)])
            self.assertIs(pipeline.get_constant_value("fields")[0][1], float)

    def test_mutable_scalar_subclasses_are_isolated_and_cached_aliases_preserved(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            number = MutableInt(10)
            setattr(number, "history", [])
            pipeline.set_constant_value("number", number)
            isolated = pipeline.get_constant_value("number")
            self.assertIsNot(isolated, number)
            getattr(isolated, "history").append(100)
            self.assertEqual(getattr(number, "history"), [])

            text = MutableString("value")
            setattr(text, "history", [])
            pipeline.set_constant_value("text", text)
            isolated_text = pipeline.get_constant_value("text")
            getattr(isolated_text, "history").append(1)
            self.assertEqual(getattr(text, "history"), [])

            block = pipeline.add_block("identity", 1)
            block.register_function(
                same_identity, ["same"],
                param_mapping={"first": "number", "second": "number"},
            )
            pipeline.run_all()
            self.assertTrue(pipeline.get_value("same"))

    def test_pandas_metadata_duplicate_columns_and_series_attrs(self) -> None:
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            frame = pd.DataFrame([[1], [2]], columns=["value"])
            frame = pd.concat([frame, pd.DataFrame([[3], [4]], columns=["value"])], axis=1)
            frame.attrs["items"] = [1]
            series = pd.Series([[5]], name="named")
            series.attrs["items"] = [2]
            pipeline.set_constant_value("frame", frame)
            pipeline.set_constant_value("series", series)
            isolated_frame = pipeline.get_constant_value("frame")
            isolated_series = pipeline.get_constant_value("series")
            self.assertEqual(list(isolated_frame.columns), ["value", "value"])
            self.assertEqual(list(isolated_frame.iloc[:, 0]), [1, 2])
            self.assertEqual(list(isolated_frame.iloc[:, 1]), [3, 4])
            self.assertEqual(isolated_frame.attrs, {"items": [1]})
            self.assertEqual(isolated_series.name, "named")
            self.assertEqual(isolated_series.attrs, {"items": [2]})
            self.assertIsNot(isolated_series.attrs["items"], series.attrs["items"])
            isolated_series.iat[0].append(6)
            self.assertEqual(series.iat[0], [5])

    def test_gate_visibility_precedence_and_digest_do_not_create_markers(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("producer", 1).register_function(produce_one, ["value"])
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("value", [9, 10])
            child.set_gate_block("value", expected_value=1)
            child.add_block("consumer", 1).register_function(read_value, ["out"])
            root.add_child_pipeline(child, 2)
            root.run_all()
            self.assertEqual(child.get_value("out"), [9, 10])
            self.assertEqual(child.manual_values["value"], [9, 10])
            self.assertEqual(child._pending_shared_constant_accesses, set())
            root._gate_level_input_digest()
            self.assertEqual(root._pending_shared_constant_accesses, set())

    def test_string_gate_protects_copy_true_constant_and_tracks_shared_access(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            value = MutatingEquality()
            pipeline.set_constant_value("enabled", value)
            expected = object()
            pipeline.set_gate_block("enabled", expected_value=expected)
            pipeline.run_all()
            self.assertEqual(pipeline.manual_values["enabled"].calls, 0)
            self.assertEqual(pipeline._pending_shared_constant_accesses, set())

            status_pipeline = PipelineHolder("status", {}, Path(tmp) / "status")
            shared = MutatingEquality()
            status_pipeline.set_constant_value("enabled", shared, copy=False)
            status_pipeline.set_gate_block("enabled", expected_value=expected)
            gate = status_pipeline.gate_block
            assert gate is not None
            verdict, message = status_pipeline._evaluate_gate_level(
                status_pipeline, gate
            )
            self.assertEqual((verdict, message), ("pass", None))
            self.assertEqual(shared.calls, 1)
            self.assertEqual(
                status_pipeline._pending_shared_constant_accesses, {"enabled"}
            )

            raising = PipelineHolder("raising", {}, Path(tmp) / "raising")
            raising.set_constant_value("enabled", RaisingEquality(), copy=False)
            raising.set_gate_block("enabled", expected_value=expected)
            gate = raising.gate_block
            assert gate is not None
            verdict, message = raising._evaluate_gate_level(raising, gate)
            self.assertEqual(verdict, "error")
            assert message is not None
            self.assertIn("RuntimeError", message)
            self.assertEqual(raising._pending_shared_constant_accesses, {"enabled"})

    def test_child_constant_precedence_over_parent_output_is_preserved(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            root.add_block("producer", 1).register_function(produce_one, ["value"])
            child = PipelineHolder("child", {}, Path(tmp) / "child")
            child.set_constant_value("value", [9, 10])
            child.add_block("consumer", 1).register_function(
                return_length, ["size"], param_mapping={"value": "value"}
            )
            root.add_child_pipeline(child, 2)
            root.run_all()
            self.assertEqual(root.get_node_output("producer", "value"), 1)
            self.assertEqual(child.get_value("size"), 2)
            self.assertEqual(child.manual_values["value"], [9, 10])

    def test_torch_grad_and_parameter_semantics_and_model_optimizer_relationships(
        self,
    ) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            tensor = torch.tensor([1.0, 2.0], requires_grad=True)
            tensor.sum().backward()
            pipeline.set_constant_value("tensor", tensor)
            isolated = pipeline.get_constant_value("tensor")
            self.assertTrue(isolated.requires_grad)
            self.assertIsNot(isolated, tensor)
            self.assertIsNot(isolated.grad, tensor.grad)
            assert isolated.grad is not None and tensor.grad is not None
            self.assertTrue(torch.equal(isolated.grad, tensor.grad))
            isolated.sum().backward()
            assert tensor.grad is not None
            self.assertTrue(torch.equal(tensor.grad, torch.tensor([1.0, 1.0])))

            parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]), requires_grad=True)
            parameter.grad = torch.tensor([3.0, 4.0])
            pipeline.set_constant_value("parameter", parameter)
            isolated_parameter = pipeline.get_constant_value("parameter")
            self.assertIs(type(isolated_parameter), torch.nn.Parameter)
            self.assertTrue(isolated_parameter.requires_grad)
            self.assertIsNot(isolated_parameter.grad, parameter.grad)
            self.assertTrue(
                torch.equal(isolated_parameter.grad, torch.tensor([3.0, 4.0]))
            )

            base = torch.tensor([1.0], requires_grad=True)
            non_leaf = base * 2
            with self.assertRaisesRegex(PersistenceError, "non-leaf"):
                pipeline.set_constant_value("non_leaf", non_leaf)

            class TensorSubclass(torch.Tensor):
                pass

            subclass = torch.tensor([1.0]).as_subclass(TensorSubclass)
            with self.assertRaisesRegex(PersistenceError, "subclass"):
                pipeline.set_constant_value("subclass", subclass)

            model = torch.nn.Linear(2, 2)
            original_weights = [parameter.detach().clone() for parameter in model.parameters()]
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            pipeline.set_constant_value(
                "state", {"model": model, "optimizer": optimizer}
            )
            state = pipeline.get_constant_value("state")
            isolated_model = state["model"]
            isolated_optimizer = state["optimizer"]
            model_params = list(isolated_model.parameters())
            optimizer_params = [
                item
                for group in isolated_optimizer.param_groups
                for item in group["params"]
            ]
            self.assertEqual(len(model_params), len(optimizer_params))
            self.assertTrue(
                all(first is second for first, second in zip(model_params, optimizer_params))
            )
            self.assertTrue(
                all(
                    first is not second and first.data_ptr() != second.data_ptr()
                    for first, second in zip(model_params, model.parameters())
                )
            )
            output = isolated_model(torch.ones(1, 2)).sum()
            output.backward()
            isolated_optimizer.step()
            self.assertTrue(
                all(
                    torch.equal(first, second)
                    for first, second in zip(original_weights, model.parameters())
                )
            )

            reverse_model = torch.nn.Linear(2, 2)
            reverse_optimizer = torch.optim.SGD(reverse_model.parameters(), lr=0.1)
            pipeline.set_constant_value(
                "reverse_state",
                {"optimizer": reverse_optimizer, "model": reverse_model},
            )
            reverse_state = pipeline.get_constant_value("reverse_state")
            reverse_model_params = list(reverse_state["model"].parameters())
            reverse_optimizer_params = [
                item
                for group in reverse_state["optimizer"].param_groups
                for item in group["params"]
            ]
            self.assertTrue(
                all(
                    first is second
                    for first, second in zip(reverse_model_params, reverse_optimizer_params)
                )
            )

    def test_root_and_earlier_child_constant_policy_conflicts(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            earlier = PipelineHolder("earlier", {}, Path(tmp) / "earlier")
            root.set_constant_value("items", [1, 2])
            earlier.set_constant_value("items", [3, 4], copy=False)
            root.add_child_pipeline(earlier, 1)
            root.add_block("consumer", 2).register_function(
                mutate_items_length,
                ["size"],
                param_mapping={"values": "items"},
            )
            root.run_all()
            self.assertEqual(root.get_value("size"), 3)
            self.assertEqual(root.manual_values["items"], [1, 2])
            self.assertEqual(earlier.manual_values["items"], [3, 4])
            self.assertEqual(root._pending_shared_constant_accesses, set())
            self.assertEqual(earlier._pending_shared_constant_accesses, set())

        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            earlier = PipelineHolder("earlier", {}, Path(tmp) / "earlier")
            root.set_constant_value("items", [1, 2], copy=False)
            earlier.set_constant_value("items", [3, 4])
            root.add_child_pipeline(earlier, 1)
            root.add_block("consumer", 2).register_function(
                mutate_items_length,
                ["size"],
                param_mapping={"values": "items"},
            )
            root.run_all()
            self.assertEqual(root.get_value("size"), 3)
            self.assertEqual(root.manual_values["items"], [1, 2, 3])
            self.assertEqual(earlier.manual_values["items"], [3, 4])

    def test_pandas_mutable_index_and_column_labels_are_isolated(self) -> None:
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            index_label = MutableLabel()
            column_label = MutableLabel()
            frame = pd.DataFrame(
                [[1]],
                index=[index_label],
                columns=[column_label],
            )
            pipeline.set_constant_value("frame", frame)
            isolated = pipeline.get_constant_value("frame")
            self.assertIsNot(isolated.index[0], index_label)
            self.assertIsNot(isolated.columns[0], column_label)
            isolated.index[0].history.append(1)
            isolated.columns[0].history.append(2)
            self.assertEqual(index_label.history, [])
            self.assertEqual(column_label.history, [])

    def test_self_referential_series_preserves_identity(self) -> None:
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            series = pd.Series([None], dtype=object)
            series.iat[0] = series
            pipeline.set_constant_value("series", series)
            isolated = pipeline.get_constant_value("series")
            self.assertIs(isolated.iat[0], isolated)
            self.assertIs(series.iat[0], series)

    def test_partial_with_class_constructor_and_shared_callable_memo(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            convert = functools.partial(float, "1.25")
            pipeline.set_constant_value("convert", convert)
            isolated = pipeline.get_constant_value("convert")
            self.assertEqual(isolated(), 1.25)
            self.assertIs(isolated.func, float)

            shared = CallableCarrier(5)
            pipeline.set_constant_value(
                "pair", {"left": shared, "right": functools.partial(shared)}
            )
            pair = pipeline.get_constant_value("pair")
            self.assertIs(pair["right"].func, pair["left"])
            self.assertIsNot(pair["left"], shared)

    def test_rebound_builtin_method_identity_and_name_are_verified(self) -> None:
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            items = [1, 2]
            pipeline.set_constant_value("append_item", items.append)
            isolated = pipeline.get_constant_value("append_item")
            self.assertIsNot(isolated.__self__, items)
            self.assertEqual(isolated.__name__, "append")
            self.assertEqual(isolated.__self__, [1, 2])

    def test_prior_outputs_override_provenance_to_output(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp))
            root.set_constant_value("value", [1], copy=True)
            values, origins = root._execution_visible_values_and_origins(
                2,
                upstream_outputs={},
                upstream_origins={},
                prior_outputs={"value": [9]},
            )
            self.assertEqual(values["value"], [9])
            self.assertIsNone(origins["value"])

    def test_categorical_index_preserves_missing_unused_and_ordered_semantics(self) -> None:
        try:
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas is not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            index = pd.CategoricalIndex(
                [1, None, 1],
                categories=[1, 2, 3],
                ordered=True,
                name="category",
            )
            frame = pd.DataFrame({"value": [10, 20, 30]}, index=index)
            pipeline.set_constant_value("frame", frame)
            isolated = pipeline.get_constant_value("frame")
            self.assertIsInstance(isolated.index, pd.CategoricalIndex)
            self.assertTrue(isolated.index.ordered)
            self.assertEqual(list(isolated.index.categories), [1, 2, 3])
            self.assertTrue(pd.isna(isolated.index[1]))
            self.assertEqual(isolated.index.name, "category")

    def test_numeric_object_and_multiindex_backing_storage_is_independent(self) -> None:
        try:
            import numpy as np
            import pandas as pd
        except ModuleNotFoundError:
            self.skipTest("pandas and numpy are not installed")
        with TemporaryDirectory() as tmp:
            pipeline = PipelineHolder("root", {}, Path(tmp))
            numeric_index = pd.Index(np.array([10, 20], dtype=np.int64))
            numeric_values = numeric_index.values
            pipeline.set_constant_value(
                "numeric", pd.DataFrame({"value": [1, 2]}, index=numeric_index)
            )
            isolated_numeric = pipeline.get_constant_value("numeric")
            self.assertFalse(
                np.shares_memory(isolated_numeric.index.values, numeric_values)
            )

            range_index = pd.RangeIndex(3, name="range")
            pipeline.set_constant_value(
                "range_index", pd.DataFrame({"value": [1, 2, 3]}, index=range_index)
            )
            isolated_range = pipeline.get_constant_value("range_index")
            self.assertFalse(
                np.shares_memory(isolated_range.index.values, range_index.values)
            )
            self.assertEqual(isolated_range.index.name, "range")

            object_index = pd.Index(np.array(["a", "b"], dtype=object))
            object_values = object_index.values
            pipeline.set_constant_value(
                "object_index", pd.DataFrame({"value": [1, 2]}, index=object_index)
            )
            isolated_object = pipeline.get_constant_value("object_index")
            self.assertFalse(
                np.shares_memory(isolated_object.index.values, object_values)
            )

            multi = pd.MultiIndex(
                levels=[pd.Index([1, 2]), pd.Index(["a", "b"])],
                codes=[[0, 1], [1, 0]],
            )
            pipeline.set_constant_value(
                "multi", pd.DataFrame({"value": [1, 2]}, index=multi)
            )
            isolated_multi = pipeline.get_constant_value("multi")
            self.assertFalse(
                np.shares_memory(
                    getattr(isolated_multi.index.levels[0], "values"),
                    getattr(multi.levels[0], "values"),
                )
            )
            self.assertFalse(
                np.shares_memory(
                    getattr(isolated_multi.index.levels[1], "values"),
                    getattr(multi.levels[1], "values"),
                )
            )
            self.assertFalse(
                np.shares_memory(isolated_multi.index.codes[0], multi.codes[0])
            )
            self.assertFalse(
                np.shares_memory(isolated_multi.index.codes[1], multi.codes[1])
            )

    def test_nested_visibility_resolution_is_linear_depth(self) -> None:
        with TemporaryDirectory() as tmp:
            root = PipelineHolder("root", {}, Path(tmp) / "root")
            current = root
            depth = 8
            for index in range(depth):
                child = PipelineHolder(f"child_{index}", {}, Path(tmp) / f"child_{index}")
                current.add_child_pipeline(child, 1)
                current = child
            original = VisibilityMixin._visible_values_and_origins_before_priority
            calls = 0

            def counted(self, *args, **kwargs):
                nonlocal calls
                calls += 1
                return original(self, *args, **kwargs)

            with patch.object(
                VisibilityMixin,
                "_visible_values_and_origins_before_priority",
                counted,
            ):
                current._visible_values_and_origins_before_priority(None)
            self.assertLessEqual(calls, depth + 2)
            self.assertGreaterEqual(calls, depth)


if __name__ == "__main__":
    unittest.main()
