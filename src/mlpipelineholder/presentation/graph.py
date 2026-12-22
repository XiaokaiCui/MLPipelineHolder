"""Read-only, registration-led graph models for pipeline inspection."""

from __future__ import annotations

import ast
import inspect
from itertools import islice
from time import perf_counter
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from ..core.base import PipelineBase
from ..core.models import ExpressionRegistration, FunctionRegistration
from ..exceptions import ResolutionError
from ..execution.function_registry import callable_signature, effective_variadic_names
from ..state.output_pointers import OutputAddress, OutputPointer, PointerResolutionError, resolve_pointer_chain


def _is_child_pipeline(node: Any) -> bool:
    return isinstance(node, PipelineBase)


def _address(pipeline: Any, node: Any, name: str) -> dict[str, str]:
    return {"pipeline": pipeline.registration_name, "node": node.registration_name, "output": name}


def _key(address: dict[str, str]) -> tuple[str, str, str]:
    return address["pipeline"], address["node"], address["output"]


def _source(kind: str, label: str, *, address: dict[str, str] | None = None, status: str = "available") -> dict[str, Any]:
    return {"kind": kind, "label": label, "address": address, "status": status}


def _output_source(address: dict[str, str]) -> dict[str, Any]:
    return _source("output", ".".join(_key(address)), address=address)


def _default_label(value: Any, depth: int = 0) -> str:
    """Show bounded built-in defaults without calling a user object's repr."""
    kind = type(value)
    if kind is str:
        return repr(value[:64]) + ("…" if len(value) > 64 else "")
    if kind is bytes:
        return repr(value[:32]) + ("…" if len(value) > 32 else "")
    if value is None or kind is bool or kind is float:
        return repr(value)
    if kind is int:
        return str(value) if value.bit_length() <= 256 else "<large int>"
    if kind in (tuple, list, dict, set, frozenset):
        if depth >= 2:
            return f"<{kind.__name__}: {len(value)} items>"
        if kind is dict:
            parts = [f"{_default_label(key, depth + 1)}: {_default_label(item, depth + 1)}"
                     for key, item in islice(value.items(), 4)]
            opening, closing = "{", "}"
        else:
            parts = [_default_label(item, depth + 1) for item in islice(value, 4)]
            opening, closing = ("[", "]") if kind is list else ("(", ")") if kind is tuple else ("{", "}")
        if len(value) > 4:
            parts.append("…")
        if kind is tuple and len(value) == 1:
            parts[0] += ","
        return opening + ", ".join(parts) + closing
    return f"<{kind.__name__} instance>"


def _expression_names(registration: ExpressionRegistration) -> list[str]:
    """Use lexical first-read order, keeping lambda parameters local to the body."""
    valid = set(registration.input_names)
    names: list[str] = []

    def visit(node: ast.AST, locals_: frozenset[str]) -> None:
        if isinstance(node, ast.Lambda):
            args = node.args
            for default in (*args.defaults, *args.kw_defaults):
                if default is not None:
                    visit(default, locals_)
            bound = {item.arg for item in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
            if args.vararg is not None:
                bound.add(args.vararg.arg)
            if args.kwarg is not None:
                bound.add(args.kwarg.arg)
            visit(node.body, locals_ | bound)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in valid and node.id not in locals_ and node.id not in names:
                names.append(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child, locals_)

    parsed = ast.parse(registration.code)
    for statement in parsed.body:
        visit(statement, frozenset())
    return names


def _expression_label(registration: ExpressionRegistration) -> str:
    parsed = ast.parse(registration.code)
    statement = parsed.body[0]
    if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
        function = statement.value.func
        if isinstance(function, ast.Name) and function.id == "print":
            return "Print"
        if isinstance(function, ast.Attribute) and isinstance(function.value, ast.Name) and function.value.id == "logger":
            return f"Logger · {function.attr}"
    if isinstance(statement, ast.Assign):
        name = registration.output_names[0] if registration.output_names else "expression"
        call = statement.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr.startswith("plot"):
            return f"Plot · {name}"
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id.startswith("plot"):
            return f"Plot · {name}"
        return name
    return "Expression"


class _GraphBuilder:
    def __init__(self, root: Any) -> None:
        self.root = root
        self.nodes: list[dict[str, Any]] = []
        self.node_by_id: dict[str, dict[str, Any]] = {}
        self._slots: dict[OutputAddress, Any] = root._public_output_slots()
        self._environments: dict[str, tuple[dict[str, Any], dict[str, Any], set[str], dict[str, Any]]] = {}
        self._current_cache: dict[tuple[int, float], dict[str, dict[str, str]]] = {}
        self._declared_cache: dict[
            tuple[int, float | None, str, bool, bool],
            list[tuple[dict[str, str], bool, bool]],
        ] = {}

    def build(self, focus: str) -> dict[str, Any]:
        started = perf_counter()
        self._collect(self.root)
        if focus not in self.node_by_id and (focus or self.nodes):
            raise ResolutionError(f"Unknown graph node: {focus}")
        for node in self.nodes:
            for registration in node["registrations"]:
                self._build_inputs(node, registration)
        consumers: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for node in self.nodes:
            for index, registration in enumerate(node["registrations"]):
                for item in registration["inputs"]:
                    address = item["designed"]["address"]
                    if address is None:
                        continue
                    consumer = {"node_id": node["id"], "registration_index": index,
                                "name": registration["name"], "order": node["order"]}
                    group = consumers.setdefault(_key(address), [])
                    if consumer not in group:
                        group.append(consumer)
        for node in self.nodes:
            for registration in node["registrations"]:
                for output in registration["outputs"]:
                    output["consumers"] = sorted(
                        consumers.get(_key(output["address"]), []),
                        key=lambda c: (c["order"], c["registration_index"], c["node_id"]),
                    )
                registration["outputs"].sort(
                    key=lambda output: (
                        bool(output["consumers"]),
                        min((c["order"] for c in output["consumers"]), default=-1),
                        output["name"],
                    )
                )
        registrations = [
            {"id": registration["id"], "node_id": node["id"], "index": registration["index"]}
            for node in self.nodes for registration in node["registrations"]
        ]
        objects = [
            {"id": item["id"], "kind": "input", "registration_id": registration["id"],
             "argument": item["argument"]}
            for node in self.nodes for registration in node["registrations"]
            for item in registration["inputs"]
        ] + [
            {"id": output["id"], "kind": "output", "address": output["address"]}
            for node in self.nodes for registration in node["registrations"]
            for output in registration["outputs"]
        ]
        edges = [
            {"input_id": item["id"], "source": item["designed"]["address"]}
            for node in self.nodes for registration in node["registrations"]
            for item in registration["inputs"] if item["designed"]["address"] is not None
        ]
        return {"schema_version": 1, "generated_at": datetime.now(UTC).isoformat(),
                "build_duration_ms": round((perf_counter() - started) * 1000, 3),
                "root": self.root.registration_name,
                "root_pipeline": self.root.registration_name,
                "runtime_strict_mode": self.root.strict_mode, "reference_mode": "strict",
                "focus": {"node_id": focus, "registration_index": 0},
                "initial_focus": {"node_id": focus, "registration_index": 0},
                "navigation": [node["id"] for node in self.nodes],
                "metadata": None, "limits": {"inputs": 32, "outputs": 32, "consumers": 16},
                "nodes": self.nodes, "registrations": registrations,
                "objects": objects, "edges": edges,
                "gate_decisions": [{"node_id": node["id"], **node["gate"]}
                                   for node in self.nodes if node["gate"] is not None]}

    def _collect(self, pipeline: Any) -> None:
        for node in pipeline._sorted_nodes():
            node_id = f"{pipeline.full_path()}/{node.registration_name}"
            is_pipeline = isinstance(node, PipelineBase)
            kind = "atom" if is_pipeline and cast(Any, node)._is_atom else "child" if is_pipeline else "block"
            registrations: list[dict[str, Any]] = []
            if kind == "atom" and (
                len(node.nodes) != 1
                or _is_child_pipeline(node.nodes[0])
                or len(node.nodes[0].functions) != 1
                or not isinstance(node.nodes[0].functions[0], FunctionRegistration)
            ):
                raise ResolutionError(f"Atom '{node_id}' must contain exactly one block and one function")
            block = node.nodes[0] if kind == "atom" else node
            if kind != "child":
                for index, registration in enumerate(block.functions):
                    is_expression = isinstance(registration, ExpressionRegistration)
                    output_names = registration.output_names if is_expression else registration.produced_output_names
                    registrations.append({
                        "id": f"{node_id}#{index}", "index": index,
                        "kind": "expression" if is_expression else "function",
                        "name": _expression_label(registration) if is_expression else registration.function_name,
                        "inputs": [],
                        "outputs": [
                            {"id": f"{node_id}#{index}:output:{slot}:{name}", "name": name,
                             "address": _address(pipeline, node, name),
                             "consumers": [], "metadata": self.root._graph_value_metadata(
                                 OutputAddress(pipeline.registration_name, node.registration_name, name)
                             ),
                             "produced": name in pipeline.producer_outputs.get(node.registration_name, {})}
                            for slot, name in enumerate(output_names)
                        ],
                    })
            model = {"id": node_id, "name": node.registration_name, "kind": kind,
                     "description": block.description if kind != "child" else None,
                     "pipeline": pipeline.full_path(), "priority": node.execution_priority,
                     "priority_group": pipeline._priority_group(node.execution_priority),
                     "order": len(self.nodes), "gate": self._gate(node) if is_pipeline else None,
                     "internal_block": block.registration_name if kind == "atom" else None,
                     "excluded_self_outputs": sorted(block.exclude_self_outputs) if kind != "child" else [],
                     "registrations": registrations, "children": []}
            self.nodes.append(model)
            self.node_by_id[node_id] = model
            if kind == "child":
                start = len(self.nodes)
                self._collect(node)
                model["children"] = [child["id"] for child in self.nodes[start:] if child["pipeline"] == node.full_path()]

    @staticmethod
    def _gate(node: Any) -> dict[str, Any] | None:
        gate = node.gate_block
        if gate is None:
            return None
        return {"kind": "config" if gate.config_field_name is not None else "callable",
                "name": gate.config_field_name or gate.registration.function_name,
                "status": "not evaluated"}

    def _registration(self, node: dict[str, Any], index: int) -> tuple[Any, Any, Any]:
        pipeline = self._pipeline_for(node["pipeline"])
        item = pipeline.nodes_by_name[node["name"]]
        block = item.nodes[0] if node["kind"] == "atom" else item
        return pipeline, block, block.functions[index]

    def _pipeline_for(self, path: str) -> Any:
        pipeline = self.root
        for name in path.split("/")[1:]:
            pipeline = pipeline.get_child_pipeline(name)
        return pipeline

    def _build_inputs(self, node: dict[str, Any], model: dict[str, Any]) -> None:
        pipeline, block, registration = self._registration(node, model["index"])
        is_atom = node["kind"] == "atom"
        upstream = pipeline._visible_outputs_before_priority(block.parent.execution_priority) if is_atom else None
        previous = pipeline.producer_outputs.get(node["name"], {}) if is_atom else None
        if node["id"] not in self._environments:
            self._environments[node["id"]] = block._build_inspection_environment(
                upstream_outputs=upstream, previous_outputs=previous
            )
        outputs, constants, previous_names, parent_config = self._environments[node["id"]]
        if isinstance(registration, ExpressionRegistration):
            descriptors = [(name, name, "input", _NO_DEFAULT) for name in _expression_names(registration)]
        else:
            descriptors = self._function_descriptors(block, registration)
        for argument, name, kind, default in descriptors:
            owner_name = node["name"] if is_atom else block.registration_name
            previous_address = {"pipeline": pipeline.registration_name if is_atom else block.parent.registration_name,
                                "node": owner_name, "output": name or ""}
            designed = self._designed_source(block.parent, block.execution_priority, name, kind, default,
                                             previous_address, previous_names)
            actual = self._actual_source(block.parent, block.execution_priority, outputs, constants,
                                         parent_config, previous_names, name, kind, default,
                                         previous_address)
            status = "unavailable" if actual["status"] == "unavailable" else (
                "unknown" if designed["status"] == "unknown" or actual["status"] == "unknown" else
                "match" if designed["kind"] == actual["kind"] and designed["address"] == actual["address"]
                and designed["label"] == actual["label"] else "mismatch"
            )
            item: dict[str, Any] = {
                "id": f"{model['id']}:input:{len(model['inputs'])}:{argument}",
                "argument": argument, "name": name, "kind": kind,
                "designed": designed, "actual": actual, "comparison": status,
                "metadata": None,
                "default_value": _default_label(default) if kind == "default" else None,
            }
            if kind == "default":
                non_strict = self._actual_source(
                    block.parent, block.execution_priority, outputs, constants,
                    parent_config, previous_names, name, kind, default,
                    previous_address, strict_mode=False,
                )
                item["default_comparison"] = {
                    "Strict mode": designed,
                    "Non-strict mode": non_strict,
                }
                item["comparison"] = "match" if (
                    designed["kind"], designed["address"], designed["label"]
                ) == (
                    non_strict["kind"], non_strict["address"], non_strict["label"]
                ) else "mismatch"
            model["inputs"].append(item)

    @staticmethod
    def _function_descriptors(block: Any, registration: FunctionRegistration) -> list[tuple[str, str | None, str, Any]]:
        descriptors: list[tuple[str, str | None, str, Any]] = []
        pos_name, kw_name = effective_variadic_names(
            registration.callable_obj, var_pos_name=registration.var_pos_name,
            var_kw_name=registration.var_kw_name
        )
        for parameter in callable_signature(registration.callable_obj).parameters.values():
            name = parameter.name
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                helper = block.registered_args.get(pos_name)
                if helper is not None:
                    descriptors.extend((f"*{name}[{i}]", item, "helper", _NO_DEFAULT)
                                       for i, item in enumerate(helper.ordered_items))
                else:
                    descriptors.append((f"*{name}", pos_name or name, "variadic", _NO_DEFAULT))
            elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
                helper = block.registered_kwargs.get(kw_name)
                if helper is not None:
                    descriptors.extend((f"**{name}.{key}", item, "helper", _NO_DEFAULT)
                                       for key, item in helper.mapping_dct.items())
                else:
                    descriptors.append((f"**{name}", kw_name or name, "variadic", _NO_DEFAULT))
            elif name in registration.param_mapping:
                mapped = registration.param_mapping[name]
                descriptors.append((name, mapped, "literal" if mapped is None else "input", _NO_DEFAULT))
            elif name == "logger":
                descriptors.append((name, name, "logger", None))
            elif parameter.default is not inspect.Parameter.empty:
                descriptors.append((name, name, "default", parameter.default))
            else:
                descriptors.append((name, name, "strict_unmapped", _NO_DEFAULT))
        return descriptors

    def _designed_source(self, scope: Any, priority: float, name: str | None, kind: str, default: Any,
                         previous_address: dict[str, str], previous: set[str]) -> dict[str, Any]:
        if kind == "logger":
            return _source("logger", "Pipeline logger")
        if kind == "literal":
            return _source("literal", "Mapped None")
        if kind == "default":
            return _source("default", f"Function default · {name}")
        if kind == "strict_unmapped":
            return _source("unavailable", f"Unmapped in strict mode · {name}", status="unavailable")
        assert name is not None
        if name in previous:
            return _output_source(previous_address)
        providers = self._declared_sources(scope, priority, name)
        if providers:
            # Provider order is the registered root traversal, not a gate
            # evaluation. A committed output is the only side-effect-free
            # evidence that a candidate is currently active.
            active = [candidate for candidate in providers if candidate[1]]
            unknown = [candidate for candidate in providers if candidate[2]]
            chosen = active[-1] if active else unknown[0] if unknown else providers[0]
            address, _active, uncertain = chosen
            source = _output_source(address)
            if not active and uncertain:
                source["status"] = "unknown"
            return source
        for candidate in self._config_and_constant_sources(scope, priority, name):
            return candidate
        if default is not _NO_DEFAULT:
            return _source("default", f"Function default · {name}")
        if kind == "variadic":
            return _source("empty", f"Empty variadic · {name}")
        return _source("unavailable", f"Unavailable · {name}", status="unavailable")

    def _actual_source(self, scope: Any, priority: float, outputs: dict[str, Any], constants: dict[str, Any],
                       parent_config: dict[str, Any], previous: set[str], name: str | None,
                       kind: str, default: Any, previous_address: dict[str, str],
                       *, strict_mode: bool | None = None) -> dict[str, Any]:
        effective_strict = self.root.strict_mode if strict_mode is None else strict_mode
        if kind in {"logger", "literal"} or (kind == "default" and effective_strict):
            return self._designed_source(scope, priority, name, kind, default, previous_address, previous)
        if kind == "strict_unmapped" and effective_strict:
            return _source("unavailable", f"Unmapped in strict mode · {name}", status="unavailable")
        if kind == "variadic" and effective_strict:
            return _source("empty", f"Empty variadic · {name}")
        assert name is not None
        try:
            value, source = scope._resolve_named_input_with_source(
                name, "graph_model", {}, outputs, parent_config,
                {name: default} if default is not _NO_DEFAULT else {}, [], set(),
                visible_constants=constants, same_node_previous_outputs=previous,
                materialize=False,
            )
        except ResolutionError:
            if kind == "variadic":
                return _source("empty", f"Empty variadic · {name}")
            return _source("unavailable", f"Unavailable · {name}", status="unavailable")
        if source.kind == "pipeline_output":
            if name in previous:
                address = previous_address
            else:
                address = self._current_sources(scope, priority).get(name)
            if address is None:
                return _source("unknown", f"Unknown producer · {name}", status="unknown")
            if isinstance(value, OutputPointer):
                try:
                    terminal, _ = resolve_pointer_chain(
                        OutputAddress(address["pipeline"], address["node"], address["output"]),
                        self._slots.__getitem__,
                    )
                    address = {"pipeline": terminal.pipeline_name, "node": terminal.node_name, "output": terminal.output_name}
                except PointerResolutionError:
                    return _source("unavailable", f"Unavailable pointer · {name}", status="unavailable")
            return _output_source(address)
        if source.kind in {"constant", "config"}:
            for candidate in self._config_and_constant_sources(scope, priority, name):
                if candidate["kind"] == source.kind:
                    return candidate
        if source.kind == "function_default":
            return _source("default", f"Function default · {name}")
        if source.kind == "logger":
            return _source("logger", "Pipeline logger")
        return _source(source.kind, f"{source.kind.replace('_', ' ').title()} · {name}")

    def _config_and_constant_sources(self, scope: Any, priority: float, name: str) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        if name in scope.manual_values:
            sources.append(_source("constant", f"Constant · {scope.full_path()}.{name}"))
        if name in scope._visible_manual_values_before_priority(priority):
            if not sources:
                owner = self._constant_owner(scope, priority, name)
                sources.append(_source("constant", f"Constant · {owner}.{name}"))
        if name in scope.config_as_dict():
            sources.append(_source("config", f"Config · {scope.full_path()}.{name}"))
        else:
            current = scope.parent_pipeline
            while current is not None:
                if name in current.config_as_dict():
                    sources.append(_source("config", f"Config · {current.full_path()}.{name}"))
                    break
                current = current.parent_pipeline
        return sources

    def _constant_owner(self, scope: Any, priority: float, name: str) -> str:
        for node in reversed(scope._sorted_nodes()):
            if node.execution_priority >= priority:
                continue
            if _is_child_pipeline(node) and name in cast(Any, node).manual_values:
                return cast(Any, node).full_path()
        current = scope.parent_pipeline
        while current is not None:
            if name in current.manual_values:
                return current.full_path()
            current = current.parent_pipeline
        return scope.full_path()

    def _declared_sources(self, scope: Any, priority: float | None, name: str,
                          *, include_parent: bool = True,
                          gate_unknown: bool = False) -> list[tuple[dict[str, str], bool, bool]]:
        key = (id(scope), priority, name, include_parent, gate_unknown)
        if key in self._declared_cache:
            return self._declared_cache[key]
        found: list[tuple[dict[str, str], bool, bool]] = []
        for node in scope._sorted_nodes():
            if priority is not None and node.execution_priority >= priority:
                break
            if name not in scope._node_declared_outputs(node):
                continue
            gated = gate_unknown or bool(getattr(node, "gate_block", None))
            if _is_child_pipeline(node) and not cast(Any, node)._is_atom:
                nested = self._declared_sources(node, None, name, include_parent=False,
                                                gate_unknown=gated)
                found.extend(nested or [(_address(scope, node, name),
                                         name in scope.producer_outputs.get(cast(Any, node).registration_name, {}), gated)])
            else:
                found.append((_address(scope, node, name),
                              name in scope.producer_outputs.get(node.registration_name, {}), gated))
        if include_parent and scope.parent_pipeline is not None and scope.execution_priority is not None:
            found = self._declared_sources(scope.parent_pipeline, scope.execution_priority, name) + found
        self._declared_cache[key] = found
        return found

    def _current_sources(self, scope: Any, priority: float) -> dict[str, dict[str, str]]:
        key = (id(scope), priority)
        if key in self._current_cache:
            return self._current_cache[key]
        sources: dict[str, dict[str, str]] = {}
        if scope.parent_pipeline is not None and scope.execution_priority is not None:
            sources.update(self._current_sources(scope.parent_pipeline, scope.execution_priority))
        for node in scope._sorted_nodes():
            if node.execution_priority >= priority:
                break
            outputs = dict(scope.producer_outputs.get(node.registration_name, {}))
            if _is_child_pipeline(node) and not cast(Any, node)._is_atom:
                outputs.update(cast(Any, node).para_value_dict)
            for name in outputs:
                if _is_child_pipeline(node) and not cast(Any, node)._is_atom:
                    source = self._nested_source(node, name)
                    if source is not None:
                        sources[name] = source
                    elif name in scope.producer_outputs.get(node.registration_name, {}):
                        sources[name] = _address(scope, node, name)
                else:
                    sources[name] = _address(scope, node, name)
        self._current_cache[key] = sources
        return sources

    def _nested_source(self, pipeline: Any, name: str) -> dict[str, str] | None:
        for node in reversed(pipeline._sorted_nodes()):
            if name in pipeline.producer_outputs.get(node.registration_name, {}):
                if _is_child_pipeline(node) and not cast(Any, node)._is_atom:
                    return self._nested_source(node, name)
                return _address(pipeline, node, name)
        return None


_NO_DEFAULT = object()


class GraphMixin:
    """Side-effect-free graph views of registrations and current source availability."""

    if TYPE_CHECKING:
        from .graph_html import PipelineGraphView
        registration_name: str = ""
        parent_pipeline: Any = None
        nodes: list[Any] = []
        nodes_by_name: dict[str, Any] = {}
        _is_atom: bool = False
        def _root_pipeline(self) -> Any: ...
        def _sorted_nodes(self) -> list[Any]: ...
        def full_path(self) -> str: ...
        def get_child_pipeline(self, pipeline_name: str) -> Any: ...

    def _graph_value_metadata(self, address: OutputAddress) -> None:
        """Reserved hook for a later version; v1 collects no value metadata."""
        return None

    def graph_model(self, *path_parts: str) -> dict[str, Any]:
        """Return a JSON-ready registration graph; never load artifacts or run gates."""
        root = self._root_pipeline()
        builder = _GraphBuilder(root)
        if path_parts:
            pipeline = self
            for part in path_parts[:-1]:
                pipeline = pipeline.get_child_pipeline(part)
            node = pipeline.nodes_by_name.get(path_parts[-1])
            if node is None:
                raise ResolutionError(f"Unknown graph node: {'/'.join(path_parts)}")
            focus = f"{pipeline.full_path()}/{node.registration_name}"
        elif self is not root and self._is_atom:
            focus = self.full_path()
        elif self is not root and self.parent_pipeline is not None:
            focus = f"{self.full_path()}/{self._sorted_nodes()[0].registration_name}" if self.nodes else self.full_path()
        else:
            focus = ""
        if not focus and root.nodes:
            focus = f"{root.full_path()}/{root._sorted_nodes()[0].registration_name}"
        model = builder.build(focus)
        if not path_parts:
            # Preserve the original first-function landing page when the
            # initial node is a child container. The node buttons still visit
            # the container itself in root execution order.
            first = builder.node_by_id.get(focus)
            while first is not None and first["kind"] == "child" and first["children"]:
                first = builder.node_by_id[first["children"][0]]
            if first is not None:
                model["focus"]["node_id"] = first["id"]
                model["initial_focus"]["node_id"] = first["id"]
        return model

    def show_graph(self, *path_parts: str) -> PipelineGraphView:
        """Return a standalone graph view, displayable directly in Jupyter."""
        from .graph_html import PipelineGraphView

        return PipelineGraphView(self.graph_model(*path_parts))
