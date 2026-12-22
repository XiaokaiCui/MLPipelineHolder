from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from typing import Any
from unittest.mock import patch

from mlpipelineholder import PipelineHolder, RegistrationError, ResolutionError
from mlpipelineholder.persistence.artifacts.store import ArtifactStore


def produce_value() -> int:
    return 4


def consume_value(value: int) -> int:
    return value + 1


def produce_four() -> tuple[int, int, int, int]:
    return 1, 2, 3, 4


def consume_a(a: int) -> int:
    return a + 1


def consume_c(c: int) -> int:
    return c + 1


def collect_order(z: int, a: int, *values: int, flag: int = 0, **extras: int) -> int:
    return z + a + sum(values) + flag + sum(extras.values())


def take_default(value: int = 10) -> int:
    return value


def take_flag_default(flag: int = 10, alpha: int = 1, beta: int = 2) -> int:
    return flag + alpha + beta


class UnrepresentableDefault:
    def __repr__(self) -> str:
        raise AssertionError("Graph must not call a user-defined repr")


def take_object_default(value: Any = UnrepresentableDefault()) -> Any:
    return value


def produce_many() -> tuple[int, ...]:
    return tuple(range(33))


def gate_callable() -> bool:
    raise AssertionError("Graph building must not execute a gate")


class CountingCopyConstant:
    copies = 0

    def __deepcopy__(self, memo: dict[int, Any]) -> "CountingCopyConstant":
        type(self).copies += 1
        return CountingCopyConstant()


class GraphModelTests(unittest.TestCase):
    @staticmethod
    def _registration(model: dict[str, Any], name: str, index: int = 0) -> dict[str, Any]:
        return next(n for n in model["nodes"] if n["name"] == name)["registrations"][index]

    def test_input_order_follows_signature_and_registered_helper_order(self) -> None:
        with TemporaryDirectory() as temp_dir:
            config = {name: i for i, name in enumerate(("zz", "aa", "second_item", "first_item", "ff", "two", "one"), 1)}
            pipeline = PipelineHolder("root", config, Path(temp_dir), strict_mode=True)
            block = pipeline.add_block("collector", 1)
            block.register_args("selected_args", ["second_item", "first_item"])
            block.register_kwargs("selected_kwargs", {"second": "two", "first": "one"})
            block.register_function(
                collect_order, ["result"],
                param_mapping={"z": "zz", "a": "aa", "flag": "ff"},
                var_pos_name="selected_args", var_kw_name="selected_kwargs",
            )
            model = pipeline.graph_model("collector")
            inputs = self._registration(model, "collector")["inputs"]
            self.assertEqual(
                [item["argument"] for item in inputs],
                ["z", "a", "*values[0]", "*values[1]", "flag", "**extras.second", "**extras.first"],
            )
            self.assertEqual(
                [item["name"] for item in inputs],
                ["zz", "aa", "second_item", "first_item", "ff", "two", "one"],
            )
            self.assertTrue(all(item["actual"]["status"] == "available" for item in inputs))
            self.assertIsNone(model["metadata"])
            self.assertTrue(all(item["metadata"] is None for item in inputs))
            json.dumps(model)

    def test_graph_preview_does_not_copy_constants_or_expose_values(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            CountingCopyConstant.copies = 0
            pipeline.set_constant_value("constant_value", CountingCopyConstant())
            self.assertEqual(CountingCopyConstant.copies, 1)
            CountingCopyConstant.copies = 0
            pipeline.add_block("consumer", 1).register_function(
                consume_value, ["result"], param_mapping={"value": "constant_value"}
            )
            model = pipeline.graph_model("consumer")
            input_item = self._registration(model, "consumer")["inputs"][0]
            self.assertEqual(input_item["actual"]["status"], "available")
            self.assertEqual(CountingCopyConstant.copies, 0)
            json.dumps(model)
            self.assertNotIn("CountingCopyConstant", json.dumps(model))

    def test_expression_first_read_order_and_valid_display_labels(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {"x": 1, "y": 2, "z": 3}, Path(temp_dir))
            block = pipeline.add_block("expression", 1)
            block.register_expression("result = x + max(z, y)")
            model = pipeline.graph_model("expression")
            registration = self._registration(model, "expression")
            self.assertEqual(registration["name"], "result")
            self.assertEqual([item["name"] for item in registration["inputs"]], ["x", "z", "y"])
            block.register_expression("print(x)", forced=True)
            self.assertEqual(self._registration(pipeline.graph_model("expression"), "expression")["name"], "Print")
            block.register_expression("logger.info(x)", forced=True)
            self.assertEqual(self._registration(pipeline.graph_model("expression"), "expression")["name"], "Logger · info")
            with self.assertRaises(RegistrationError):
                block.register_expression("plot(x)")
            block.register_expression("chart = frame.plot()", forced=True)
            self.assertEqual(
                self._registration(pipeline.graph_model("expression"), "expression")["name"],
                "Plot · chart",
            )

    def test_output_order_uses_first_registered_consumer_then_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            pipeline.add_block("source", 1).register_function(produce_four, ["z_unused", "c", "a", "b_unused"])
            first = pipeline.add_block("first_consumer", 2)
            first.register_function(consume_c, ["out_c"], param_mapping={"c": "c"})
            first.register_function(consume_a, ["out_a"], param_mapping={"a": "a"})
            outputs = self._registration(pipeline.graph_model("source"), "source")["outputs"]
            self.assertEqual([item["name"] for item in outputs], ["b_unused", "z_unused", "a", "c"])
            self.assertEqual(outputs[2]["consumers"][0]["node_id"], "root/first_consumer")
            self.assertEqual(outputs[2]["consumers"][0]["registration_index"], 1)

    def test_designed_producer_prefers_last_committed_then_first_unknown_then_lowest(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            for name, priority in (("first", 1.1), ("second", 1.2)):
                child = PipelineHolder(name, {}, Path(temp_dir) / name)
                child.add_block("produce", 1).register_function(produce_value, ["value"])
                child.add_gate_block(gate_callable)
                pipeline.add_child_pipeline(child, priority)
            pipeline.add_block("consumer", 2).register_function(
                consume_value, ["result"], param_mapping={"value": "value"}
            )
            with patch("mlpipelineholder.execution.gate_block.GateBlock.evaluate", side_effect=AssertionError("gate executed")):
                first = self._registration(pipeline.graph_model("consumer"), "consumer")["inputs"][0]
                self.assertEqual(first["designed"]["address"]["pipeline"], "first")
                self.assertEqual(first["designed"]["status"], "unknown")
                self.assertEqual(first["actual"]["status"], "unavailable")
                # Committed values prove which registered provider is active without gate evaluation.
                second_child = pipeline.get_child_pipeline("second")
                second_child.producer_outputs["produce"] = {"value": 8}
                second_child.para_value_dict["value"] = 8
                pipeline.producer_outputs["second"] = {"value": 8}
                now = self._registration(pipeline.graph_model("consumer"), "consumer")["inputs"][0]
                self.assertEqual(now["designed"]["address"]["pipeline"], "second")
                self.assertEqual(now["actual"]["address"]["pipeline"], "second")

    def test_default_comparison_uses_strict_and_non_strict_sources(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {"value": 7}, Path(temp_dir))
            pipeline.add_block("defaults", 1).register_function(take_default, ["out"])
            item = self._registration(pipeline.graph_model("defaults"), "defaults")["inputs"][0]
            self.assertEqual(item["designed"]["kind"], "default")
            self.assertEqual(item["default_value"], "10")
            self.assertEqual(item["actual"]["kind"], "config")
            self.assertEqual(list(item["default_comparison"]), ["Strict mode", "Non-strict mode"])
            self.assertEqual(item["comparison"], "mismatch")
            pipeline.set_strict_mode(True)
            item = self._registration(pipeline.graph_model("defaults"), "defaults")["inputs"][0]
            self.assertEqual(item["actual"]["kind"], "default")
            self.assertEqual(item["comparison"], "mismatch")

    def test_default_display_is_bounded_and_does_not_run_user_repr(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            pipeline.add_block("defaults", 1).register_function(take_object_default, ["out"])
            item = self._registration(pipeline.graph_model("defaults"), "defaults")["inputs"][0]
            self.assertEqual(item["default_value"], "<UnrepresentableDefault instance>")
            self.assertIn("value = &lt;UnrepresentableDefault instance&gt;", pipeline.show_graph("defaults")._repr_html_())

    def test_excluded_self_output_uses_upstream_source_in_graph(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            pipeline.add_block("source", 1).register_function(produce_value, ["value"])
            pipeline.add_block("target", 2, exclude_self_outputs={"value"}).register_function(
                consume_value, ["value"], param_mapping={"value": "value"}
            )
            pipeline.run_all()
            model = pipeline.graph_model("target")
            node = next(node for node in model["nodes"] if node["name"] == "target")
            self.assertEqual(node["excluded_self_outputs"], ["value"])
            item = node["registrations"][0]["inputs"][0]
            upstream = {"pipeline": "root", "node": "source", "output": "value"}
            self.assertEqual(item["designed"]["address"], upstream)
            self.assertEqual(item["actual"]["address"], upstream)
            source = self._registration(model, "source")
            self.assertEqual(source["outputs"][0]["consumers"][0]["node_id"], "root/target")
            self.assertEqual(node["registrations"][0]["outputs"][0]["consumers"], [])
            self.assertIn("Ignored self-outputs", pipeline.show_graph("target")._repr_html_())

            pipeline.create_atom_child_pipeline(
                "atom", 3, consume_value, output_variable_names="value",
                param_mapping={"value": "value"}, exclude_self_outputs=["value"],
            )
            atom = next(node for node in pipeline.graph_model("atom")["nodes"] if node["name"] == "atom")
            self.assertEqual(atom["excluded_self_outputs"], ["value"])
            self.assertEqual(atom["registrations"][0]["inputs"][0]["designed"]["address"],
                             {"pipeline": "root", "node": "target", "output": "value"})

    def test_missing_expression_input_is_unavailable_not_an_implicit_default(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            pipeline.add_block("expression", 1).register_expression("result = missing + 1")
            item = self._registration(pipeline.graph_model("expression"), "expression")["inputs"][0]
            self.assertEqual(item["designed"]["status"], "unavailable")
            self.assertEqual(item["actual"]["status"], "unavailable")

    def test_nested_producer_uses_exact_internal_address(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHolder("root", {}, tmp / "root")
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_value, ["value"])
            pipeline.add_child_pipeline(child, 1)
            pipeline.add_block("consumer", 2).register_function(
                consume_value, ["result"], param_mapping={"value": "value"}
            )
            pipeline.run_all()
            item = self._registration(pipeline.graph_model("consumer"), "consumer")["inputs"][0]
            address = {"pipeline": "child", "node": "inner", "output": "value"}
            self.assertEqual(item["designed"]["address"], address)
            self.assertEqual(item["actual"]["address"], address)
            self.assertEqual(item["comparison"], "match")
            self.assertEqual(child.get_value("value"), 4)

    def test_artifact_and_gate_are_not_loaded_or_called(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            producer = pipeline.add_block("producer", 1)
            producer.register_function(produce_value, ["value"], save_to_disk=["value"])
            pipeline.add_block("consumer", 2).register_function(consume_value, ["result"])
            pipeline.run_all()
            with patch.object(ArtifactStore, "load", side_effect=AssertionError("loaded")), patch.object(
                pipeline, "_copy_value", side_effect=AssertionError("copied")
            ):
                preview = self._registration(pipeline.graph_model("consumer"), "consumer")["inputs"][0]
                self.assertEqual(preview["actual"]["address"], {"pipeline": "root", "node": "producer", "output": "value"})
                rendered = pipeline.show_graph("consumer")
                content = rendered._repr_html_()
                self.assertIn("application/json", content)
                self.assertIn("Previous function", content)

    def test_fixed_caps_keep_full_model_and_escape_embedded_json(self) -> None:
        from mlpipelineholder.presentation.graph_html import render_graph

        with TemporaryDirectory() as temp_dir:
            names = [f"v{i}" for i in range(33)]
            pipeline = PipelineHolder("root", {name: i for i, name in enumerate(names)}, Path(temp_dir))
            pipeline.add_block("wide", 1).register_expression("result = " + " + ".join(names))
            model = pipeline.graph_model("wide")
            self.assertEqual(len(self._registration(model, "wide")["inputs"]), 33)
            self.assertEqual(model["limits"], {"inputs": 32, "outputs": 32, "consumers": 16})
            model["nodes"][0]["registrations"][0]["name"] = "</script><script>alert(1)</script>"
            html = render_graph(model)
            self.assertNotIn("</script><script>alert(1)</script>", html)
            self.assertIn("\\u003c/script>", html)
            self.assertIn("not shown", html)

    def test_output_and_consumer_caps_are_renderer_only(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            names = ["shared"] + [f"unused_{i:02}" for i in range(32)]
            pipeline.add_block("source", 1).register_function(produce_many, names)
            for index in range(17):
                pipeline.add_block(f"consumer_{index:02}", index + 2).register_function(
                    consume_value, [f"output_{index:02}"], param_mapping={"value": "shared"}
                )
            graph = pipeline.graph_model("source")
            outputs = self._registration(graph, "source")["outputs"]
            self.assertEqual(len(outputs), 33)
            self.assertEqual(outputs[0]["name"], "unused_00")
            self.assertEqual(outputs[-1]["name"], "shared")
            self.assertEqual(len(outputs[-1]["consumers"]), 17)
            self.assertEqual(outputs[-1]["consumers"][0]["node_id"], "root/consumer_00")
            self.assertEqual(graph["limits"], {"inputs": 32, "outputs": 32, "consumers": 16})
            self.assertGreaterEqual(graph["build_duration_ms"], 0)

    @unittest.skipUnless(shutil.which("google-chrome"), "Chrome is not installed")
    def test_browser_navigation_keeps_registration_index_and_static_fallback(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHolder("root", {}, tmp / "project")
            pipeline.add_block("source", 1).register_function(produce_value, ["value"])
            block = pipeline.add_block("target", 2)
            block.register_function(consume_value, ["first"], param_mapping={"value": "value"})
            block.register_function(take_default, ["second"], param_mapping={"value": "value"})
            script = ("<script>const g=document.querySelector('.mlp-graph'),q=x=>g.querySelector(x);"
                      "document.body.dataset.initial=q('.indicator').textContent;"
                      "q('.next').click();document.body.dataset.next=q('.indicator').textContent;"
                      "q('svg .clickable').dispatchEvent(new MouseEvent('click',{bubbles:true}));"
                      "document.body.dataset.producer=q('.indicator').textContent;"
                      "q('.back').click();document.body.dataset.back=q('.indicator').textContent;"
                      "document.body.dataset.fallbackHidden=String(q('.static-fallback').hidden);</script>")
            page = tmp / "graph.html"
            page.write_text(pipeline.show_graph("target")._repr_html_().replace("</body>", script + "</body>"))
            result = subprocess.run(
                ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", "--virtual-time-budget=3000", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            self.assertIn('data-initial="consume_value (1/2)"', result.stdout)
            self.assertIn('data-next="take_default (2/2)"', result.stdout)
            self.assertIn('data-producer="produce_value"', result.stdout)
            self.assertIn('data-back="take_default (2/2)"', result.stdout)
            self.assertIn('data-fallback-hidden="true"', result.stdout)

    @unittest.skipUnless(shutil.which("google-chrome"), "Chrome is not installed")
    def test_browser_layout_tooltip_pan_and_zoom(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            pipeline = PipelineHolder("root", {"flag": 7}, tmp / "project")
            pipeline.add_block("source", 1).register_function(produce_four, ["value", "unused_a", "unused_b", "unused_c"])
            for index in range(3):
                pipeline.add_block(f"consumer_{index}", index + 2).register_function(
                    consume_value, [f"result_{index}"], param_mapping={"value": "value"}
                )
            pipeline.add_block("defaults", 5).register_function(take_flag_default, ["default_result"])
            script = ("<script>const g=document.querySelector('.mlp-graph'),q=s=>g.querySelector(s),svg=q('svg');"
                      "const circles=[...svg.querySelectorAll('g.clickable circle')];"
                      "document.body.dataset.consumerColumn=String(circles.length===3&&circles.every(e=>e.getAttribute('cx')==='1250'));"
                      "document.body.dataset.consumerRows=String(circles.map(e=>+e.getAttribute('cy')).join(',')==='240,322,404');"
                      "document.body.dataset.compactOutputs=String([...svg.querySelectorAll('g[role=img] rect')].map(e=>+e.getAttribute('y')+14).join(',')==='90,140,190,240');"
                      "document.body.dataset.consumerSize=String(circles.every(e=>e.getAttribute('r')==='30')&&q('g[role=img] ellipse').getAttribute('ry')==='32');"
                      "document.body.dataset.labelsBelow=String([...svg.querySelectorAll('g.clickable')].every(n=>+n.querySelector('text').getAttribute('y')>+n.querySelector('circle').getAttribute('cy')));"
                      "const largeHeight=svg.clientHeight;"
                      "const first=svg.viewBox.baseVal.width;svg.dispatchEvent(new WheelEvent('wheel',{bubbles:true,cancelable:true,clientX:400,clientY:480,deltaY:-100}));"
                      "document.body.dataset.zoomed=String(svg.viewBox.baseVal.width<first);"
                      "svg.dispatchEvent(new WheelEvent('wheel',{bubbles:true,cancelable:true,clientX:400,clientY:480,deltaY:100}));"
                      "document.body.dataset.zoomedOut=String(Math.abs(svg.viewBox.baseVal.width-first)<0.01);"
                      "const before=svg.viewBox.baseVal.x;svg.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true,pointerId:2,button:0,clientX:50,clientY:400}));"
                      "window.dispatchEvent(new PointerEvent('pointermove',{pointerId:2,clientX:100,clientY:400}));"
                      "window.dispatchEvent(new PointerEvent('pointerup',{pointerId:2}));"
                      "document.body.dataset.panned=String(svg.viewBox.baseVal.x<before);"
                      "q('.reset-view').click();document.body.dataset.reset=String(svg.viewBox.baseVal.width===first&&svg.viewBox.baseVal.x===0);"
                      "q('svg .clickable').dispatchEvent(new MouseEvent('click',{bubbles:true}));"
                      "document.body.dataset.producerCircle=String(!!q('svg .clickable circle')&&!q('svg .clickable ellipse'));"
                      "const focus=svg.querySelector('g[role=img]:has(ellipse)');"
                      "document.body.dataset.functionNameInside=String(Math.abs(+focus.querySelector('text').getAttribute('y')-+focus.querySelector('ellipse').getAttribute('cy'))<1);"
                      "document.body.dataset.adaptiveHeight=String(largeHeight>svg.clientHeight&&svg.clientHeight===220);</script>")
            page = tmp / "graph.html"
            page.write_text(pipeline.show_graph("source")._repr_html_().replace("</body>", script + "</body>"))
            result = subprocess.run(
                ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", "--window-size=1200,900", "--virtual-time-budget=3000", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            for name in ("consumer-column", "consumer-rows", "compact-outputs", "consumer-size", "labels-below",
                         "zoomed", "zoomed-out", "panned", "reset", "producer-circle", "function-name-inside", "adaptive-height"):
                self.assertIn(f'data-{name}="true"', result.stdout.split("<main", 1)[0], name)

            default_script = ("<script>const g=document.querySelector('.mlp-graph'),svg=g.querySelector('svg'),input=svg.querySelector('g[role=img]');"
                              "const wrapper=document.createElement('div');wrapper.style.transform='translate(100px,40px) scale(.85)';g.before(wrapper);wrapper.append(g);"
                              "document.body.dataset.defaultText=String([...g.querySelectorAll('svg .object-label')].some(n=>n.textContent==='flag = 10'));"
                              "document.body.dataset.compactInputs=String([...svg.querySelectorAll('g[role=img] rect')].slice(0,3).map(n=>+n.getAttribute('y')+14).join(',')==='90,140,190');"
                              "input.dispatchEvent(new PointerEvent('pointerenter',{bubbles:true,clientX:300,clientY:330}));"
                              "const tip=g.querySelector('.tip'),r=tip.getBoundingClientRect();"
                              "document.body.dataset.tipPosition=String(Math.abs(r.left-300)<1&&Math.abs(r.top-330)<1);"
                              "document.body.dataset.tipValue=String(tip.textContent.includes('Default value: 10')&&tip.textContent.includes('Strict and non-strict sources differ'));</script>")
            page.write_text(pipeline.show_graph("defaults")._repr_html_().replace("</body>", default_script + "</body>"))
            result = subprocess.run(
                ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", "--virtual-time-budget=3000", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            for name in ("default-text", "compact-inputs", "tip-position", "tip-value"):
                self.assertIn(f'data-{name}="true"', result.stdout.split("<main", 1)[0], name)

    def test_graph_apis_no_longer_accept_overrides(self) -> None:
        with TemporaryDirectory() as temp_dir:
            pipeline = PipelineHolder("root", {}, Path(temp_dir))
            pipeline.add_block("block", 1).register_function(produce_value, ["out"], param_mapping={})
            with self.assertRaises(TypeError):
                pipeline.graph_model("block", overrides={"value": 1})  # pyright: ignore[reportCallIssue]
            with self.assertRaises(TypeError):
                pipeline.show_graph("block", overrides={"value": 1})  # pyright: ignore[reportCallIssue]
            self.assertEqual(pipeline.graph_model("block")["metadata"], None)

    def test_descriptions_round_trip_and_atom_definition_changes(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = PipelineHolder("root", {}, Path(temp_dir) / "project")
            block = root.add_block("plain", 1, description="First line\n<plain & safe>")
            block.register_function(produce_value, ["value"])
            root.create_atom_child_pipeline(
                "atom", 2, produce_value, output_variable_names="atom_value",
                description="Atom <safe> & reusable",
            )
            atom = root.get_child_pipeline("atom")
            root.create_atom_child_pipeline(
                "atom", 2, produce_value, output_variable_names="atom_value",
                description="Atom <safe> & reusable",
            )
            self.assertIs(root.get_child_pipeline("atom"), atom)
            self.assertEqual(atom.nodes[0].description, "Atom <safe> & reusable")

            model = root.graph_model("plain")
            self.assertEqual(model["nodes"][0]["description"], "First line\n<plain & safe>")
            self.assertEqual(model["nodes"][1]["description"], "Atom <safe> & reusable")
            html = root.show_graph("plain")._repr_html_()
            self.assertIn("First line\n&lt;plain &amp; safe&gt;", html)
            self.assertNotIn("<plain & safe>", html)

            bundle = Path(temp_dir) / "bundle"
            root.save_pipeline(bundle)
            loaded = PipelineHolder.load_pipeline(bundle, forced_deleting=True, trust_project=True)
            self.assertEqual(loaded.get_block("plain").description, block.description)
            self.assertEqual(loaded.get_child_pipeline("atom").nodes[0].description, atom.nodes[0].description)
            self.assertEqual(loaded.graph_model("atom")["nodes"][1]["description"], atom.nodes[0].description)

            root.create_atom_child_pipeline(
                "atom", 2, produce_value, output_variable_names="atom_value",
                description="Updated description",
            )
            self.assertIs(root.get_child_pipeline("atom"), atom)
            self.assertEqual(root.get_child_pipeline("atom").nodes[0].description, "Updated description")

    def test_description_updates_preserve_produced_and_downstream_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = PipelineHolder("root", {}, Path(temp_dir) / "project")
            root.add_block("source", 1, description="Initial").register_function(produce_value, ["value"])
            root.add_block("consumer", 2).register_function(consume_value, ["result"])
            root.create_atom_child_pipeline("atom", 3, produce_value, output_variable_names="atom_value", description="Old")
            root.run_all()
            before = (root.get_value("value"), root.get_value("result"), root.get_value("atom_value"))
            history = len(root.run_history)
            atom = root.get_child_pipeline("atom")

            root.set_node_description("source", "Updated source")
            root.set_node_description("atom", "Updated atom")
            root.create_atom_child_pipeline("atom", 3, produce_value, output_variable_names="atom_value", description="Updated again")

            self.assertIs(root.get_child_pipeline("atom"), atom)
            self.assertEqual((root.get_value("value"), root.get_value("result"), root.get_value("atom_value")), before)
            self.assertEqual(len(root.run_history), history)
            self.assertEqual(root.graph_model("source")["nodes"][0]["description"], "Updated source")
            self.assertEqual(root.graph_model("atom")["nodes"][2]["description"], "Updated again")
            bundle = Path(temp_dir) / "updated_bundle"
            root.save_pipeline(bundle)
            loaded = PipelineHolder.load_pipeline(bundle, forced_deleting=True, trust_project=True)
            self.assertEqual(loaded.get_block("source").description, "Updated source")
            self.assertEqual(loaded.get_child_pipeline("atom").nodes[0].description, "Updated again")
            with self.assertRaisesRegex(RegistrationError, "description"):
                root.set_node_description("source", 3)  # pyright: ignore[reportArgumentType]
            with self.assertRaisesRegex(RegistrationError, "not a block or atom"):
                child = PipelineHolder("child", {}, Path(temp_dir) / "child")
                root.add_child_pipeline(child, 4)
                root.set_node_description("child", "Not supported")

    def test_description_only_expression_reregistration_keeps_outputs(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = PipelineHolder("root", {"base": 2}, Path(temp_dir) / "root")
            block = root.add_block("expression", 1, description="Before")
            block.register_expression("value = base + 1")
            root.run_all()
            self.assertIs(root.add_block("expression", 1, description="After"), block)
            block.register_expression("value = base + 1")
            self.assertEqual(root.get_value("value"), 3)
            root.add_block("expression", 1)
            self.assertEqual(block.description, "After")

    def test_child_first_graph_lands_on_function_but_node_buttons_visit_boundary(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHolder("root", {}, tmp / "root")
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_value, ["value"])
            root.add_child_pipeline(child, 1)
            model = root.graph_model()
            self.assertEqual(model["focus"]["node_id"], "root/child/inner")
            self.assertEqual(model["navigation"], ["root/child", "root/child/inner"])
            self.assertEqual(root.graph_model("child")["focus"]["node_id"], "root/child")

    @unittest.skipUnless(shutil.which("google-chrome"), "Chrome is not installed")
    def test_browser_child_first_focus_and_boundary_navigation(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHolder("root", {}, tmp / "root")
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_value, ["value"])
            root.add_child_pipeline(child, 1)
            script = ("<script>const g=document.querySelector('.mlp-graph'),q=s=>g.querySelector(s);"
                      "document.body.dataset.initial=q('.location').textContent;"
                      "q('.prev-node').click();document.body.dataset.boundary=q('.location').textContent;"
                      "q('.next-node').click();document.body.dataset.inner=q('.location').textContent;</script>")
            page = tmp / "graph.html"
            page.write_text(root.show_graph()._repr_html_().replace("</body>", script + "</body>"))
            result = subprocess.run(
                ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", "--virtual-time-budget=3000", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            self.assertIn('data-initial="root/child / inner"', result.stdout)
            self.assertIn('data-boundary="root / child"', result.stdout)
            self.assertIn('data-inner="root/child / inner"', result.stdout)

    def test_invalid_descriptions_do_not_replace_registered_nodes(self) -> None:
        with TemporaryDirectory() as temp_dir:
            root = PipelineHolder("root", {}, Path(temp_dir) / "project")
            block = root.add_block("block", 1, description="Keep")
            with self.assertRaisesRegex(RegistrationError, "description"):
                root.add_block("block", 1, description=5)  # pyright: ignore[reportArgumentType]
            self.assertIs(root.get_block("block"), block)
            root.create_atom_child_pipeline("atom", 2, produce_value, output_variable_names="value", description="Keep")
            atom = root.get_child_pipeline("atom")
            with self.assertRaisesRegex(RegistrationError, "description"):
                root.create_atom_child_pipeline(
                    "atom", 2, produce_value, output_variable_names="value",
                    description=5,  # pyright: ignore[reportArgumentType]
                )
            self.assertIs(root.get_child_pipeline("atom"), atom)

    def test_navigation_follows_root_run_all_node_traversal(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHolder("root", {}, tmp / "root")
            root.add_block("first", 1).register_function(produce_value, ["first_value"])
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_value, ["inner_value"])
            grandchild = PipelineHolder("grandchild", {}, tmp / "grandchild")
            grandchild.add_block("leaf", 1).register_function(produce_value, ["leaf_value"])
            child.add_child_pipeline(grandchild, 2)
            root.add_child_pipeline(child, 2)
            root.create_atom_child_pipeline("atom", 3, produce_value, output_variable_names="atom_value")
            root.add_block("alternative_a", 4.1).register_function(produce_value, ["a_value"])
            root.add_block("alternative_b", 4.2).register_function(produce_value, ["b_value"])
            root.add_block("empty", 5)
            expected = [
                "root/first", "root/child", "root/child/inner",
                "root/child/grandchild", "root/child/grandchild/leaf", "root/atom",
                "root/alternative_a", "root/alternative_b", "root/empty",
            ]
            self.assertEqual(root.graph_model("child", "inner")["navigation"], expected)
            self.assertEqual(child.graph_model("inner")["navigation"], expected)
            self.assertEqual(root.graph_model("child")["focus"]["node_id"], "root/child")

    @unittest.skipUnless(shutil.which("google-chrome"), "Chrome is not installed")
    def test_browser_node_buttons_visit_child_boundaries_and_descriptions(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHolder("root", {}, tmp / "root")
            root.add_block("first", 1, description="First step").register_function(produce_value, ["first_value"])
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1, description="Inner step").register_function(produce_value, ["inner_value"])
            root.add_child_pipeline(child, 2)
            root.create_atom_child_pipeline("atom", 3, produce_value, output_variable_names="atom_value", description="Atom <safe>")
            root.add_block("last", 4).register_function(produce_value, ["last_value"])
            script = ("<script>const g=document.querySelector('.mlp-graph'),q=s=>g.querySelector(s);"
                      "document.body.dataset.first=q('.location').textContent;"
                      "document.body.dataset.firstDescription=q('.description').textContent;"
                      "document.body.dataset.firstDisabled=String(q('.prev-node').disabled);"
                      "q('.next-node').click();document.body.dataset.child=q('.location').textContent;"
                      "q('.next-node').click();document.body.dataset.inner=q('.location').textContent;"
                      "q('.next-node').click();document.body.dataset.atom=q('.location').textContent;"
                      "document.body.dataset.atomDescription=q('.description').textContent;"
                      "q('.next-node').click();document.body.dataset.last=q('.location').textContent;"
                      "document.body.dataset.lastDisabled=String(q('.next-node').disabled);"
                      "q('.prev-node').click();document.body.dataset.previous=q('.location').textContent;"
                      "document.body.dataset.position=q('.node-position').textContent;</script>")
            page = tmp / "graph.html"
            page.write_text(root.show_graph("first")._repr_html_().replace("</body>", script + "</body>"))
            result = subprocess.run(
                ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu",
                 "--disable-dev-shm-usage", "--virtual-time-budget=3000", "--dump-dom", page.as_uri()],
                capture_output=True, text=True, timeout=25,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            for attribute, value in (
                ("first", "root / first"), ("first-description", "First step"),
                ("first-disabled", "true"), ("child", "root / child"),
                ("inner", "root/child / inner"), ("atom", "root / atom"),
                ("atom-description", "Atom &lt;safe&gt;"), ("last", "root / last"),
                ("last-disabled", "true"), ("previous", "root / atom"),
                ("position", "Node 4/5"),
            ):
                self.assertIn(f'data-{attribute}="{value}"', result.stdout, attribute)

    def test_atom_and_child_navigation_and_empty_pipeline(self) -> None:
        with TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            root = PipelineHolder("root", {}, tmp / "root")
            empty = root.graph_model()
            self.assertEqual(empty["nodes"], [])
            child = PipelineHolder("child", {}, tmp / "child")
            child.add_block("inner", 1).register_function(produce_value, ["inner_value"])
            root.add_child_pipeline(child, 1)
            root.create_atom_child_pipeline("atom", 2, produce_value, output_variable_names="atom_value")
            graph = root.graph_model("atom")
            atom = next(node for node in graph["nodes"] if node["kind"] == "atom")
            container = next(node for node in graph["nodes"] if node["kind"] == "child")
            self.assertEqual(len(atom["registrations"]), 1)
            self.assertEqual(container["children"], ["root/child/inner"])
            self.assertEqual(graph["focus"]["node_id"], "root/atom")
            atom_instance = root.get_child_pipeline("atom")
            atom_instance.nodes.append(atom_instance.nodes[0])
            with self.assertRaisesRegex(ResolutionError, "exactly one block"):
                root.graph_model("atom")
