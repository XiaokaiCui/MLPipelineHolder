"""Value access: outputs, constants, and artifact materialization."""

from __future__ import annotations

import copy
import functools
import sys
import types
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from enum import Enum
from pathlib import Path, PosixPath, PurePath, PurePosixPath, PureWindowsPath, WindowsPath
from typing import TYPE_CHECKING, Any, overload
from uuid import UUID
from weakref import WeakKeyDictionary

from ..core.constants import _IMMUTABLE_TYPES, _MISSING
from ..core.models import (
    ArtifactRecord,
    CallableValueReference,
    DataclassValueReference,
    RuntimeCallableReference,
    RuntimeValueReference,
    TorchStateArtifactRecord,
)
from ..exceptions import PersistenceError, ResolutionError
from ..execution.context import in_execution_code
from ..integrations.optuna.support import (
    OPTUNA_STUDY_SERIALIZER,
    is_optuna_sampler,
    is_optuna_study,
    isolate_study,
)
from ..state.output_pointers import (
    OutputPointer,
    PointerResolutionError,
    resolve_pointer_chain,
)

from ..core.base import PipelineBase


_CONSTANT_IMMUTABLE_EXACT_TYPES: tuple[type, ...] = (
    PurePath,
    PurePosixPath,
    PureWindowsPath,
    Path,
    PosixPath,
    WindowsPath,
    UUID,
    range,
    timedelta,
)


def _is_child_pipeline(node: object) -> bool:
    return isinstance(node, PipelineBase)


class ValueAccessMixin:
    """Reading and materializing produced outputs and pipeline constants."""

    if TYPE_CHECKING:
        para_value_dict: dict[str, Any] = {}
        manual_values: dict[str, Any] = {}
        _constant_copy_policies: dict[str, bool] = {}
        _pending_shared_constant_accesses: set[str] = set()
        _clean_constant_baseline: dict[str, dict[str, Any]] | None = None
        producer_outputs: dict[str, dict[str, Any]] = {}
        artifact_registry: dict[str, Any] = {}
        _optuna_study_provenance: WeakKeyDictionary[Any, tuple[str, str]] = (
            WeakKeyDictionary()
        )
        nodes_by_name: dict[str, Any] = {}
        registration_name: str = ""
        artifact_store: Any = None
        logger: Any = None

        def _tree_constant_names(self) -> set[str]: ...
        def _incoming_parent_outputs(self) -> dict[str, Any]: ...
        def _descendant_visible_value(self, variable_name: str) -> Any: ...
        def _visible_output_names(self) -> set[str]: ...
        def _visible_constant_names(self) -> set[str]: ...
        def _incoming_parent_manual_values(self) -> dict[str, Any]: ...
        def _visible_constant_owners_before_priority(
            self, priority: float | None
        ) -> dict[str, Any]: ...
        def _record_shared_constant_access(self, variable_name: str) -> None: ...
        def _preserve_managed_study_provenance(self, source: Any, target: Any) -> None: ...
        def _root_pipeline(self) -> Any: ...
        def _select_node_at_or_below_priority(self, priority: int) -> Any: ...
        def _log_selected_node(
            self,
            node: Any,
            *,
            operation: str,
            requested_priority: int | None,
        ) -> None: ...
        def _root_pipeline(self) -> Any: ...
        def _pipeline_by_name(self, pipeline_name: str) -> Any: ...
        @staticmethod
        def _restore_callable_value(reference: CallableValueReference) -> Any: ...
        @staticmethod
        def _validate_builtin_name_conflict(name: str, owner_label: str) -> None: ...
        def _replace_local_node_output(
            self,
            node: Any,
            variable_name: str,
            value: Any,
            *,
            copy: bool,
            verbose: bool,
        ) -> None: ...

    def get_value(self, variable_name: str) -> Any:
        value = self._get_unmaterialized_value(variable_name)
        return self._materialize_stored_value(
            value,
            f"Cannot get value '{variable_name}': it was saved as a placeholder "
            f"({value.reason}) and cannot be restored; recreate or reset the value"
            if isinstance(value, (RuntimeValueReference, DataclassValueReference))
            else "",
        )

    def _get_unmaterialized_value(self, variable_name: str) -> Any:
        if variable_name in self._tree_constant_names():
            raise ResolutionError(
                f"Cannot get value '{variable_name}': name is a pipeline constant; use get_constant_value instead"
            )
        if variable_name in self.para_value_dict:
            value = self.para_value_dict[variable_name]
        else:
            upstream_outputs = self._incoming_parent_outputs()
            if variable_name in upstream_outputs:
                value = upstream_outputs[variable_name]
            else:
                value = self._descendant_visible_value(variable_name)
                if value is _MISSING:
                    raise ResolutionError(f"Unknown pipeline value: {variable_name}")
        return value

    def list_visible_output(self) -> set[str]:
        """Return a detached set of produced output names visible without side effects.

        Own and descendant outputs plus upstream ancestor and earlier-sibling
        outputs count by stored key, including ``None`` and deferred values,
        without materialization.
        """
        return self._visible_output_names()

    def has_visible_output(
        self, variable_name: str
    ) -> bool:
        """Report key-based produced-output visibility without materialization or side effects."""
        return variable_name in self._visible_output_names()

    def get_node_output(
        self, node_name: str, output_name: str
    ) -> Any:
        """Return one materialized output produced by an immediate block or atom."""
        node = self.nodes_by_name.get(node_name)
        if node is None:
            raise ResolutionError(
                f"Unknown immediate child node '{node_name}' in pipeline '{self.registration_name}'"
            )
        if _is_child_pipeline(node):
            if not node._is_atom:
                raise ResolutionError(
                    f"Node '{node_name}' is not a block or atom pipeline"
                )
            values_by_priority: dict[float, Any] = {}
            for internal_node in node._sorted_nodes():
                outputs = node.producer_outputs.get(
                    internal_node.registration_name,
                    {},
                )
                if output_name not in outputs:
                    continue
                priority = internal_node.execution_priority
                if priority is None:
                    raise ResolutionError(
                        f"Node '{internal_node.registration_name}' has no execution priority"
                    )
                value = outputs[output_name]
                values_by_priority[priority] = node._materialize_stored_value(
                    value,
                    f"Cannot get node output '{node_name}.{output_name}': it was saved "
                    f"as a placeholder ({value.reason}) and cannot be restored"
                    if isinstance(value, (RuntimeValueReference, DataclassValueReference))
                    else "",
                )
            if not values_by_priority:
                raise ResolutionError(
                    f"Node '{node_name}' has no produced output named '{output_name}'"
                )
            if len(values_by_priority) == 1:
                return next(iter(values_by_priority.values()))
            return values_by_priority
        outputs = self.producer_outputs.get(node_name, {})
        if output_name not in outputs:
            raise ResolutionError(
                f"Node '{node_name}' has no produced output named '{output_name}'"
            )
        value = outputs[output_name]
        return self._materialize_stored_value(
            value,
            f"Cannot get node output '{node_name}.{output_name}': it was saved as a "
            f"placeholder ({value.reason}) and cannot be restored"
            if isinstance(value, (RuntimeValueReference, DataclassValueReference))
            else "",
        )

    @overload
    def get_selected_node_output(
        self,
        output_names: str,
        *,
        priority: int | None = ...,
        node_name: str | None = ...,
    ) -> Any: ...

    @overload
    def get_selected_node_output(
        self,
        output_names: list[str] | tuple[str, ...],
        *,
        priority: int | None = ...,
        node_name: str | None = ...,
    ) -> tuple[Any, ...]: ...

    def get_selected_node_output(
        self,
        output_names: str | list[str] | tuple[str, ...],
        *,
        priority: int | None = None,
        node_name: str | None = None,
    ) -> Any | tuple[Any, ...]:
        """Return materialized outputs from a node selected by priority or name."""
        if priority is None and node_name is None:
            raise ValueError("priority or node_name must be provided")
        if node_name is not None and (
            not isinstance(node_name, str) or not node_name.strip()
        ):
            raise ValueError("node_name must be a non-empty string")

        return_tuple = isinstance(output_names, (list, tuple))
        if isinstance(output_names, str):
            names = [output_names]
        elif return_tuple:
            names = list(output_names)
        else:
            raise TypeError(
                "output_names must be a string, list of strings, or tuple of strings"
            )
        if not names or any(
            not isinstance(name, str) or not name.strip() for name in names
        ):
            raise ValueError("output_names must contain non-empty strings")

        selected = (
            self._select_node_at_or_below_priority(priority)
            if priority is not None
            else None
        )
        if node_name is not None:
            named_node = self.nodes_by_name.get(node_name)
            if named_node is None:
                raise ResolutionError(
                    f"Unknown immediate child node '{node_name}' in pipeline "
                    f"'{self.registration_name}'"
                )
            if selected is not None and selected is not named_node:
                raise ResolutionError(
                    f"Priority {priority} selects node '{selected.registration_name}', "
                    f"not '{node_name}'"
                )
            selected = named_node
        if selected is None:
            raise ResolutionError("Cannot select a node")

        self._log_selected_node(
            selected,
            operation="get_selected_node_output",
            requested_priority=priority,
        )
        values = tuple(
            self._get_selected_node_output(selected, output_name)
            for output_name in names
        )
        return values if return_tuple else values[0]

    def _get_selected_node_output(self, node: Any, output_name: str) -> Any:
        if _is_child_pipeline(node) and node._is_atom:
            return self.get_node_output(node.registration_name, output_name)
        outputs = self.producer_outputs.get(node.registration_name, {})
        if output_name not in outputs:
            raise ResolutionError(
                f"Node '{node.registration_name}' has no produced output named "
                f"'{output_name}'"
            )
        value = outputs[output_name]
        return self._materialize_stored_value(
            value,
            f"Cannot get selected node output "
            f"'{node.registration_name}.{output_name}': it was saved as a "
            f"placeholder ({value.reason}) and cannot be restored"
            if isinstance(value, (RuntimeValueReference, DataclassValueReference))
            else "",
        )

    def set_node_output(
        self,
        node_name: str,
        output_name: str,
        value: Any,
        *,
        copy: bool = True,
        verbose: bool = False,
    ) -> None:
        """Replace one output produced by an immediate block or atom."""
        self._validate_builtin_name_conflict(output_name, owner_label="pipeline value")
        node = self.nodes_by_name.get(node_name)
        if node is None:
            raise ResolutionError(
                f"Unknown immediate child node '{node_name}' in pipeline '{self.registration_name}'"
            )
        if _is_child_pipeline(node):
            if not node._is_atom:
                raise ResolutionError(
                    f"Node '{node_name}' is not a block or atom pipeline"
                )
            producers = [
                internal_node
                for internal_node in node._sorted_nodes()
                if output_name
                in node.producer_outputs.get(internal_node.registration_name, {})
            ]
            if not producers:
                raise ResolutionError(
                    f"Node '{node_name}' has no produced output named '{output_name}'"
                )
            if len(producers) > 1:
                priorities = [
                    internal_node.execution_priority for internal_node in producers
                ]
                raise ResolutionError(
                    f"Node '{node_name}' has multiple produced outputs named "
                    f"'{output_name}' at priorities {priorities}; cannot set it "
                    "unambiguously"
                )
            node._replace_local_node_output(
                producers[0],
                output_name,
                value,
                copy=copy,
                verbose=verbose,
            )
            return
        outputs = self.producer_outputs.get(node_name, {})
        if output_name not in outputs:
            raise ResolutionError(
                f"Node '{node_name}' has no produced output named '{output_name}'"
            )
        self._replace_local_node_output(
            node,
            output_name,
            value,
            copy=copy,
            verbose=verbose,
        )

    def _materialize_stored_value(
        self,
        value: Any,
        placeholder_error: str,
    ) -> Any:
        if isinstance(value, OutputPointer):
            try:
                owner_address, terminal = resolve_pointer_chain(
                    value.destination,
                    self._root_pipeline()._read_output_address,
                )
            except PointerResolutionError as exc:
                raise ResolutionError(str(exc)) from exc
            owner = self._pipeline_by_name(owner_address.pipeline_name)
            return owner._materialize_stored_value(terminal, placeholder_error)
        if isinstance(value, TorchStateArtifactRecord):
            return value
        if isinstance(value, CallableValueReference):
            return self._restore_callable_value(value)
        if isinstance(value, ArtifactRecord):
            materialized = self.artifact_store.load(value)
            if value.serializer == "optuna-study" and is_optuna_study(materialized):
                owner_kind = value.metadata.get("study_owner_kind")
                owner_key = value.metadata.get("study_owner_key")
                if isinstance(owner_kind, str) and isinstance(owner_key, str):
                    self._root_pipeline()._optuna_study_provenance[materialized] = (
                        owner_kind,
                        owner_key,
                    )
            return materialized
        if isinstance(value, (RuntimeValueReference, DataclassValueReference)):
            raise ResolutionError(placeholder_error)
        return value

    def _resolve_stored_terminal(self, value: Any) -> tuple[Any, Any]:
        if not isinstance(value, OutputPointer):
            return self, value
        try:
            owner_address, terminal = resolve_pointer_chain(
                value.destination,
                self._root_pipeline()._read_output_address,
            )
        except PointerResolutionError as exc:
            raise ResolutionError(str(exc)) from exc
        return self._pipeline_by_name(owner_address.pipeline_name), terminal

    def get_constant_value(
        self, variable_name: str
    ) -> Any:
        visible = dict(self._incoming_parent_manual_values())
        visible.update(self.manual_values)
        if variable_name not in visible:
            raise ResolutionError(f"Unknown pipeline constant: {variable_name}")
        owner = self._visible_constant_owners_before_priority(None).get(variable_name)
        if owner is None:
            owner = self
        raw_value = visible[variable_name]
        copy_policy = bool(owner._constant_copy_policies.get(variable_name, False))
        value = self._materialize_stored_value(
            raw_value,
            f"Cannot get constant '{variable_name}': it was saved as a placeholder "
            f"({raw_value.reason}) and cannot be restored; reset it with set_constant_value"
            if isinstance(raw_value, (RuntimeValueReference, DataclassValueReference))
            else "",
        )
        if copy_policy:
            if not (
                isinstance(raw_value, ArtifactRecord)
                and raw_value.serializer != OPTUNA_STUDY_SERIALIZER
            ):
                original_value = value
                value = owner._isolate_constant_value(
                    value, variable_name=variable_name
                )
                owner._preserve_managed_study_provenance(original_value, value)
        elif in_execution_code():
            owner._record_shared_constant_access(variable_name)
        return value

    def _preserve_managed_study_provenance(self, source: Any, target: Any) -> None:
        if source is target or not (
            is_optuna_study(source) and is_optuna_study(target)
        ):
            return
        root = self._root_pipeline()
        provenance = root._optuna_study_provenance.get(source)
        if provenance is not None:
            root._optuna_study_provenance[target] = provenance

    def _record_shared_constant_access(self, variable_name: str) -> None:
        if variable_name not in self.manual_values:
            return
        if self._constant_copy_policies.get(variable_name, False):
            return
        if self._clean_constant_baseline is not None:
            return
        self._pending_shared_constant_accesses.add(variable_name)

    @classmethod
    def _is_immutable_value(cls, value: Any) -> bool:
        if isinstance(value, _IMMUTABLE_TYPES):
            return True
        if isinstance(value, (tuple, frozenset)):
            return all(cls._is_immutable_value(item) for item in value)
        return False

    @classmethod
    def _is_mutable_value(cls, value: Any) -> bool:
        return not cls._is_immutable_value(value)

    @classmethod
    def _is_shared_constant_template(cls, value: Any) -> bool:
        if isinstance(value, (type, types.ModuleType, Enum)):
            return True
        if type(value) is timezone:
            return True
        if type(value).__module__ == "zoneinfo" and type(value).__name__ == "ZoneInfo":
            return True
        return False

    @classmethod
    def _is_constant_immutable_value(cls, value: Any) -> bool:
        if type(value) in _IMMUTABLE_TYPES:
            return True
        if type(value) in _CONSTANT_IMMUTABLE_EXACT_TYPES:
            return True
        if type(value) in (date, datetime, time):
            if type(value) is date:
                return True
            tzinfo = value.tzinfo
            return tzinfo is None or cls._is_shared_constant_template(tzinfo)
        if type(value) is tuple or type(value) is frozenset:
            return all(cls._is_constant_immutable_value(item) for item in value)
        if type(value) is slice:
            return all(
                cls._is_constant_immutable_value(part)
                for part in (value.start, value.stop, value.step)
            )
        return False

    @classmethod
    def _is_constant_mutable_value(cls, value: Any) -> bool:
        return not (
            cls._is_constant_immutable_value(value)
            or cls._is_shared_constant_template(value)
        )

    @classmethod
    def _callable_is_safely_reusable(cls, value: Any) -> bool:
        if isinstance(value, (types.BuiltinFunctionType, types.BuiltinMethodType)):
            owner_object = getattr(value, "__self__", None)
            if owner_object is None or isinstance(owner_object, types.ModuleType):
                return True
            return cls._is_constant_immutable_value(owner_object)
        if not isinstance(value, types.FunctionType):
            return False
        if value.__closure__:
            return False
        if getattr(value, "__dict__", None):
            return False
        defaults = value.__defaults__ or ()
        if any(not cls._is_constant_immutable_value(item) for item in defaults):
            return False
        kwdefaults = value.__kwdefaults__ or {}
        if any(not cls._is_constant_immutable_value(item) for item in kwdefaults.values()):
            return False
        return True

    @classmethod
    def _isolate_constant_value(
        cls, value: Any, *, variable_name: str | None = None
    ) -> Any:
        return cls._isolate_constant_recursive(
            value,
            variable_name=variable_name,
            memo={},
            active=set(),
        )

    @classmethod
    def _isolate_constant_recursive(
        cls,
        value: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        value_id = id(value)
        if value_id in memo:
            return memo[value_id]
        if cls._is_constant_immutable_value(value) or cls._is_shared_constant_template(value):
            return value
        if isinstance(value, ArtifactRecord):
            result = replace(
                value,
                metadata=cls._isolate_constant_recursive(
                    value.metadata,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                ),
            )
            memo[value_id] = result
            return result
        if isinstance(value, TorchStateArtifactRecord):
            result = replace(
                value,
                metadata=cls._isolate_constant_recursive(
                    value.metadata,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                ),
            )
            memo[value_id] = result
            return result
        if isinstance(
            value,
            (
                CallableValueReference,
                RuntimeValueReference,
                DataclassValueReference,
                RuntimeCallableReference,
            ),
        ):
            raise cls._constant_isolation_error(
                variable_name,
                f"value of type {type(value).__name__} is an internal reference and cannot be isolated",
            )
        if is_optuna_study(value):
            try:
                result = isolate_study(value)
            except MemoryError:
                raise
            except Exception as exc:
                raise cls._constant_isolation_error(
                    variable_name,
                    f"Optuna Study could not be isolated: {type(exc).__name__}: {exc}",
                ) from exc
            memo[value_id] = result
            return result
        if is_optuna_sampler(value):
            raise cls._constant_isolation_error(
                variable_name,
                "Optuna sampler state cannot be independently isolated",
            )
        if type(value) is dict:
            result_dict: dict[Any, Any] = {}
            memo[value_id] = result_dict
            for key, item in value.items():
                copied_key = cls._isolate_constant_recursive(
                    key,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                copied_item = cls._isolate_constant_recursive(
                    item,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                result_dict[copied_key] = copied_item
            return result_dict
        if type(value) is list:
            result_list: list[Any] = []
            memo[value_id] = result_list
            for item in value:
                result_list.append(
                    cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                )
            return result_list
        if type(value) is set:
            result_set: set[Any] = set()
            memo[value_id] = result_set
            for item in value:
                result_set.add(
                    cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                )
            return result_set
        if type(value) is tuple:
            if value_id in active:
                raise cls._constant_isolation_error(
                    variable_name,
                    "cyclic tuple references cannot be isolated safely",
                )
            active.add(value_id)
            try:
                items = [
                    cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for item in value
                ]
            finally:
                active.discard(value_id)
            if value_id in memo:
                return memo[value_id]
            result_tuple = tuple(items)
            memo[value_id] = result_tuple
            return result_tuple
        if type(value) is frozenset:
            if value_id in active:
                raise cls._constant_isolation_error(
                    variable_name,
                    "cyclic frozenset references cannot be isolated safely",
                )
            active.add(value_id)
            try:
                items = [
                    cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for item in value
                ]
            finally:
                active.discard(value_id)
            result_frozenset = frozenset(items)
            memo[value_id] = result_frozenset
            return result_frozenset
        if type(value) is slice:
            start = cls._isolate_constant_recursive(
                value.start,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            stop = cls._isolate_constant_recursive(
                value.stop,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            step = cls._isolate_constant_recursive(
                value.step,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result_slice = (
                value
                if start is value.start and stop is value.stop and step is value.step
                else slice(start, stop, step)
            )
            memo[value_id] = result_slice
            return result_slice
        if type(value) in (datetime, time) and value.tzinfo is not None:
            isolated_tzinfo = cls._isolate_constant_recursive(
                value.tzinfo,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            if isolated_tzinfo is value.tzinfo:
                return value
            result_datetime = value.replace(
                tzinfo=isolated_tzinfo,
                fold=value.fold,
            )
            memo[value_id] = result_datetime
            return result_datetime
        pd = sys.modules.get("pandas")
        if pd is not None and type(value) in (pd.DataFrame, pd.Series):
            return cls._copy_pandas_isolated(
                value,
                pd,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
        np = sys.modules.get("numpy")
        if np is not None and type(value) is np.ndarray:
            return cls._copy_numpy_isolated(
                value,
                np,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
        dd = sys.modules.get("dask.dataframe")
        if dd is not None and type(value) in (dd.DataFrame, dd.Series):
            raise cls._constant_isolation_error(
                variable_name,
                "Dask collections cannot be independently isolated",
            )
        torch = sys.modules.get("torch")
        if torch is not None:
            torch_nn = sys.modules.get("torch.nn")
            if torch_nn is not None and isinstance(value, torch_nn.Parameter):
                if type(value) is not torch_nn.Parameter:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"PyTorch Parameter subclass '{type(value).__name__}' cannot be isolated safely",
                    )
                return cls._copy_torch_parameter(
                    value,
                    torch_nn=torch_nn,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
            if type(value) is torch.Tensor:
                return cls._copy_torch_tensor(
                    value,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
            if isinstance(value, torch.Tensor):
                raise cls._constant_isolation_error(
                    variable_name,
                    f"PyTorch Tensor subclass '{type(value).__name__}' cannot be isolated safely",
                )
            if torch_nn is not None and isinstance(value, torch_nn.Module):
                try:
                    result_module = copy.deepcopy(value, memo)
                except MemoryError:
                    raise
                except Exception as exc:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"PyTorch module could not be copied: {type(exc).__name__}: {exc}",
                    ) from exc
                if result_module is value:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"PyTorch module '{type(value).__name__}' returned the original object while copying",
                    )
                memo[value_id] = result_module
                return result_module
            torch_optim = sys.modules.get("torch.optim")
            if torch_optim is not None and isinstance(value, torch_optim.Optimizer):
                try:
                    result_optimizer = copy.deepcopy(value, memo)
                except MemoryError:
                    raise
                except Exception as exc:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"PyTorch optimizer could not be copied: {type(exc).__name__}: {exc}",
                    ) from exc
                if result_optimizer is value:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"PyTorch optimizer '{type(value).__name__}' returned the original object while copying",
                    )
                memo[value_id] = result_optimizer
                return result_optimizer
        if callable(value):
            return cls._isolate_callable(
                value,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
        try:
            isolated = copy.deepcopy(value, memo)
        except MemoryError:
            raise
        except Exception as exc:
            raise cls._constant_isolation_error(
                variable_name,
                f"{type(value).__name__} could not be copied: {type(exc).__name__}: {exc}",
            ) from exc
        if isolated is value:
            raise cls._constant_isolation_error(
                variable_name,
                f"{type(value).__name__} returned the original object while copying",
            )
        memo[value_id] = isolated
        return isolated

    @classmethod
    def _copy_pandas_index_isolated(
        cls,
        index: Any,
        pd: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        index_id = id(index)
        if index_id in memo:
            return memo[index_id]
        if not type(index).__module__.startswith("pandas"):
            raise cls._constant_isolation_error(
                variable_name,
                f"pandas index type '{type(index).__name__}' cannot be isolated safely",
            )
        if index_id in active:
            raise cls._constant_isolation_error(
                variable_name,
                "cyclic pandas index references cannot be isolated safely",
            )
        active.add(index_id)
        try:
            if type(index) is pd.MultiIndex:
                levels = [
                    cls._copy_pandas_index_isolated(
                        level,
                        pd,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for level in index.levels
                ]
                names = tuple(
                    cls._isolate_constant_recursive(
                        name,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for name in index.names
                )
                if all(
                    copied is original
                    for copied, original in zip(levels, index.levels)
                ) and all(copied is original for copied, original in zip(names, index.names)):
                    result = index.copy(deep=False)
                else:
                    result = pd.MultiIndex(
                        levels=levels,
                        codes=[code.copy() for code in index.codes],
                        names=list(names),
                        sortorder=index.sortorder,
                        verify_integrity=False,
                    )
                memo[index_id] = result
                return result
            copied_name = cls._isolate_constant_recursive(
                index.name,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            if type(index) is pd.RangeIndex:
                if copied_name is index.name:
                    result = index.copy(deep=False)
                else:
                    result = pd.RangeIndex(
                        index.start,
                        index.stop,
                        index.step,
                        name=copied_name,
                    )
                memo[index_id] = result
                return result
            if type(index) is pd.CategoricalIndex:
                categories = cls._copy_pandas_index_isolated(
                    index.categories,
                    pd,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                copied_codes = index.codes.copy()
                result = pd.CategoricalIndex.from_codes(
                    copied_codes,
                    categories=categories,
                    ordered=index.ordered,
                    name=copied_name,
                )
                memo[index_id] = result
                return result
            if index.dtype == object:
                if type(index) is not pd.Index:
                    raise cls._constant_isolation_error(
                        variable_name,
                        f"object pandas index type '{type(index).__name__}' cannot be isolated safely",
                    )
                labels = [
                    cls._isolate_constant_recursive(
                        label,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for label in index.tolist()
                ]
                if all(
                    copied is original
                    for copied, original in zip(labels, index.tolist())
                ) and copied_name is index.name:
                    result = index.copy(deep=False)
                else:
                    result = pd.Index(
                        labels,
                        name=copied_name,
                        dtype=index.dtype,
                        tupleize_cols=False,
                    )
                memo[index_id] = result
                return result
            if copied_name is index.name:
                result = index.copy(deep=False)
            else:
                result = index.rename(copied_name)
            memo[index_id] = result
            return result
        finally:
            active.discard(index_id)

    @classmethod
    def _copy_pandas_isolated(
        cls,
        value: Any,
        pd: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        value_id = id(value)
        if type(value) is pd.Series:
            result = value.copy(deep=True)
            memo[value_id] = result
            if value.dtype == object:
                for row_index in range(len(value)):
                    original = value.iat[row_index]
                    copied = cls._isolate_constant_recursive(
                        original,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    if copied is not original:
                        result.iat[row_index] = copied
            copied_index = cls._copy_pandas_index_isolated(
                value.index,
                pd,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result.index = copied_index
            copied_name = cls._isolate_constant_recursive(
                value.name,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result.name = copied_name
            attrs = getattr(value, "attrs", None)
            if isinstance(attrs, dict):
                copied_attrs = cls._isolate_constant_recursive(
                    attrs,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                result.attrs = copied_attrs
            return result
        if type(value) is pd.DataFrame:
            result = value.copy(deep=True)
            memo[value_id] = result
            for column_index in range(value.shape[1]):
                if value.dtypes.iloc[column_index] == object:
                    for row_index in range(value.shape[0]):
                        original = value.iat[row_index, column_index]
                        copied = cls._isolate_constant_recursive(
                            original,
                            variable_name=variable_name,
                            memo=memo,
                            active=active,
                        )
                        if copied is not original:
                            result.iat[row_index, column_index] = copied
            copied_index = cls._copy_pandas_index_isolated(
                value.index,
                pd,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            copied_columns = cls._copy_pandas_index_isolated(
                value.columns,
                pd,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result.index = copied_index
            result.columns = copied_columns
            attrs = getattr(value, "attrs", None)
            if isinstance(attrs, dict):
                copied_attrs = cls._isolate_constant_recursive(
                    attrs,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                result.attrs = copied_attrs
            return result
        return cls._isolate_constant_recursive(
            value,
            variable_name=variable_name,
            memo=memo,
            active=active,
        )

    @classmethod
    def _copy_numpy_isolated(
        cls,
        value: Any,
        np: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        value_id = id(value)
        if not value.dtype.hasobject:
            result = value.copy()
            memo[value_id] = result
            return result
        result = np.empty(value.shape, dtype=value.dtype)
        memo[value_id] = result
        if value.dtype.names is None:
            for index in np.ndindex(value.shape):
                result[index] = cls._isolate_constant_recursive(
                    value[index],
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
            return result
        result[...] = value
        for field_name in value.dtype.names:
            field_dtype = value.dtype[field_name]
            if not field_dtype.hasobject:
                continue
            for index in np.ndindex(value.shape):
                result[field_name][index] = cls._isolate_constant_recursive(
                    value[field_name][index],
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
        return result

    @classmethod
    def _copy_torch_tensor(
        cls,
        value: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        if value.requires_grad and not value.is_leaf:
            raise cls._constant_isolation_error(
                variable_name,
                "non-leaf PyTorch tensors with requires_grad=True cannot preserve their autograd graph",
            )
        result = value.detach().clone()
        if value.requires_grad:
            result.requires_grad_(True)
        memo[id(value)] = result
        if value.grad is not None:
            grad = cls._isolate_constant_recursive(
                value.grad,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result.grad = grad
        return result

    @classmethod
    def _copy_torch_parameter(
        cls,
        value: Any,
        *,
        torch_nn: Any,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        if value.requires_grad and not value.is_leaf:
            raise cls._constant_isolation_error(
                variable_name,
                "non-leaf PyTorch Parameters with requires_grad=True cannot preserve their autograd graph",
            )
        tensor_result = value.detach().clone()
        result_param = torch_nn.Parameter(
            tensor_result,
            requires_grad=value.requires_grad,
        )
        memo[id(value)] = result_param
        if value.grad is not None:
            grad = cls._isolate_constant_recursive(
                value.grad,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            result_param.grad = grad
        return result_param

    @classmethod
    def _isolate_callable(
        cls,
        value: Any,
        *,
        variable_name: str | None,
        memo: dict[int, Any],
        active: set[int],
    ) -> Any:
        if cls._callable_is_safely_reusable(value):
            return value
        if isinstance(value, (types.BuiltinFunctionType, types.BuiltinMethodType)):
            owner_object = getattr(value, "__self__", None)
            if owner_object is None or isinstance(owner_object, types.ModuleType):
                return value
            if isinstance(owner_object, type):
                raise cls._constant_isolation_error(
                    variable_name,
                    f"built-in callable '{getattr(value, '__name__', value)}' is bound to a mutable class",
                )
            isolated_owner = cls._isolate_constant_recursive(
                owner_object,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            if isolated_owner is owner_object:
                raise cls._constant_isolation_error(
                    variable_name,
                    f"built-in callable '{getattr(value, '__name__', value)}' could not isolate its bound owner",
                )
            method_name = getattr(value, "__name__", None)
            if not isinstance(method_name, str):
                raise cls._constant_isolation_error(
                    variable_name,
                    "bound built-in callable does not expose a method name",
                )
            rebound = getattr(isolated_owner, method_name, None)
            if (
                not callable(rebound)
                or getattr(rebound, "__self__", None) is not isolated_owner
                or getattr(rebound, "__name__", None) != method_name
            ):
                raise cls._constant_isolation_error(
                    variable_name,
                    f"bound built-in method '{method_name}' could not be rebound to the isolated owner",
                )
            memo[id(value)] = rebound
            return rebound
        if isinstance(value, types.FunctionType):
            if value.__closure__:
                detail = f"function '{value.__qualname__}' has closure state and cannot be isolated safely"
            elif getattr(value, "__dict__", None):
                detail = f"function '{value.__qualname__}' has mutable attributes"
            else:
                detail = f"function '{value.__qualname__}' has mutable defaults"
            raise cls._constant_isolation_error(variable_name, detail)
        if isinstance(value, types.MethodType):
            function = value.__func__
            if not cls._callable_is_safely_reusable(function):
                raise cls._constant_isolation_error(
                    variable_name,
                    f"callable method '{function.__qualname__}' has mutable state",
                )
            owner_object = value.__self__
            if isinstance(owner_object, type):
                raise cls._constant_isolation_error(
                    variable_name,
                    f"callable method '{function.__qualname__}' is bound to a mutable class",
                )
            if cls._is_constant_immutable_value(owner_object):
                return value
            isolated_owner = cls._isolate_constant_recursive(
                owner_object,
                variable_name=variable_name,
                memo=memo,
                active=active,
            )
            if isolated_owner is owner_object:
                raise cls._constant_isolation_error(
                    variable_name,
                    f"callable method '{function.__qualname__}' could not isolate its bound instance",
                )
            rebound = types.MethodType(function, isolated_owner)
            memo[id(value)] = rebound
            return rebound
        if isinstance(value, functools.partial):
            if id(value) in active:
                raise cls._constant_isolation_error(
                    variable_name,
                    "cyclic partial callable cannot be isolated safely",
                )
            active.add(id(value))
            try:
                isolated_function = cls._isolate_constant_recursive(
                    value.func,
                    variable_name=variable_name,
                    memo=memo,
                    active=active,
                )
                isolated_args = tuple(
                    cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for item in value.args
                )
                isolated_keywords = {
                    key: cls._isolate_constant_recursive(
                        item,
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    for key, item in (value.keywords or {}).items()
                }
                result = functools.partial(
                    isolated_function, *isolated_args, **isolated_keywords
                )
                memo[id(value)] = result
                attributes = getattr(value, "__dict__", None)
                if attributes:
                    copied_attributes = cls._isolate_constant_recursive(
                        dict(attributes),
                        variable_name=variable_name,
                        memo=memo,
                        active=active,
                    )
                    result.__dict__.update(copied_attributes)
                return result
            finally:
                active.discard(id(value))
        try:
            isolated = copy.deepcopy(value, memo)
        except MemoryError:
            raise
        except Exception as exc:
            raise cls._constant_isolation_error(
                variable_name,
                f"callable could not be copied: {type(exc).__name__}: {exc}",
            ) from exc
        if isolated is value:
            raise cls._constant_isolation_error(
                variable_name,
                f"callable {type(value).__name__} has mutable state that cannot be isolated",
            )
        memo[id(value)] = isolated
        return isolated

    @staticmethod
    def _constant_isolation_error(
        variable_name: str | None, detail: str
    ) -> PersistenceError:
        label = (
            f"constant '{variable_name}'"
            if variable_name is not None
            else "constant value"
        )
        return PersistenceError(
            f"Cannot create an isolated copy of {label}: {detail}. "
            "Register it with copy=False if shared mutable state is intentional, "
            "or provide a supported copyable object."
        )

    def list_visible_constant(self) -> set[str]:
        """Return a detached set of constant names visible without side effects.

        Own constants plus ancestor and earlier-sibling constants count by
        stored key, including ``None`` and deferred values, without
        materialization. Later siblings and descendant-owned constants are
        excluded.
        """
        return self._visible_constant_names()

    def has_visible_constant(
        self, variable_name: str
    ) -> bool:
        """Report key-based constant visibility without materialization or side effects."""
        return variable_name in self._visible_constant_names()

    @staticmethod
    def _copy_value(value: Any) -> Any:
        try:
            import pandas as pd  # type: ignore

            if isinstance(value, (pd.DataFrame, pd.Series)):
                return value.copy(deep=True)
        except Exception:
            pass
        try:
            import numpy as np  # type: ignore

            if isinstance(value, np.ndarray):
                return value.copy()
        except Exception:
            pass
        try:
            import dask.dataframe as dd  # type: ignore

            if isinstance(value, dd.DataFrame):
                return value.copy()
        except Exception:
            pass
        try:
            import torch  # type: ignore

            if isinstance(value, torch.Tensor):
                return value.detach().clone()
        except Exception:
            pass
        return copy.deepcopy(value)

    def _snapshot_value(
        self, variable_name: str, value: Any, *, verbose: bool
    ) -> Any:
        """Return a deep copy of a mutable value so later in-place mutation
        outside the pipeline cannot affect the stored value. Values that
        cannot be deep-copied are stored by reference with a warning;
        metadata records and callables always pass through unchanged.
        """
        if isinstance(
            value,
            (
                ArtifactRecord,
                TorchStateArtifactRecord,
                CallableValueReference,
                RuntimeValueReference,
                RuntimeCallableReference,
            ),
        ) or callable(value) or is_optuna_study(value) or is_optuna_sampler(value):
            return value
        if not self._is_mutable_value(value):
            return value
        try:
            snapshot = self._copy_value(value)
        except Exception:
            self.logger.warning(
                f"Value '{variable_name}' is not deep-copyable; stored by reference"
            )
            return value
        if verbose:
            self.logger.info(f"Value '{variable_name}' deeply copied")
        return snapshot

    def _snapshot_runtime_state(
        self,
    ) -> tuple[
        dict[str, dict[str, Any]],
        dict[str, Any],
        dict[str, ArtifactRecord],
        dict[str, Any],
        dict[str, bool],
        set[str],
    ]:
        return (
            {name: dict(outputs) for name, outputs in self.producer_outputs.items()},
            dict(self.para_value_dict),
            dict(self.artifact_registry),
            dict(self.manual_values),
            dict(self._constant_copy_policies),
            set(self._pending_shared_constant_accesses),
        )

    def _restore_runtime_state(
        self,
        snapshot: tuple[
            dict[str, dict[str, Any]],
            dict[str, Any],
            dict[str, ArtifactRecord],
            dict[str, Any],
            dict[str, bool],
            set[str],
        ],
    ) -> None:
        (
            producer_outputs,
            para_values,
            artifacts,
            manual_values,
            copy_policies,
            pending_accesses,
        ) = snapshot
        self.producer_outputs = {name: dict(outputs) for name, outputs in producer_outputs.items()}
        self.para_value_dict = dict(para_values)
        self.artifact_registry = dict(artifacts)
        self.manual_values = dict(manual_values)
        self._constant_copy_policies = dict(copy_policies)
        self._pending_shared_constant_accesses = set(pending_accesses)
