"""Value access: outputs, constants, and artifact materialization."""

from __future__ import annotations

import copy
import functools
import types
from dataclasses import replace
from typing import TYPE_CHECKING, Any, overload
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
    def _callable_is_safely_reusable(cls, value: Any) -> bool:
        if isinstance(value, (types.BuiltinFunctionType, types.BuiltinMethodType)):
            return True
        if not isinstance(value, types.FunctionType):
            return False
        if getattr(value, "__dict__", None):
            return False
        for cell in value.__closure__ or ():
            try:
                cell_value = cell.cell_contents
            except ValueError:
                return False
            if not cls._is_immutable_value(cell_value):
                return False
        defaults = value.__defaults__ or ()
        if any(not cls._is_immutable_value(item) for item in defaults):
            return False
        kwdefaults = value.__kwdefaults__ or {}
        if any(not cls._is_immutable_value(item) for item in kwdefaults.values()):
            return False
        return True

    @classmethod
    def _isolate_callable(cls, value: Any, *, variable_name: str | None) -> Any:
        if cls._callable_is_safely_reusable(value):
            return value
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
            isolated_owner = cls._isolate_constant_value(
                owner_object, variable_name=variable_name
            )
            if isolated_owner is owner_object:
                raise cls._constant_isolation_error(
                    variable_name,
                    f"callable method '{function.__qualname__}' could not isolate its bound instance",
                )
            return types.MethodType(function, isolated_owner)
        if isinstance(value, functools.partial):
            isolated_function = cls._isolate_callable(
                value.func, variable_name=variable_name
            )
            isolated_args = tuple(
                cls._isolate_constant_value(item, variable_name=variable_name)
                for item in value.args
            )
            isolated_keywords = {
                key: cls._isolate_constant_value(item, variable_name=variable_name)
                for key, item in (value.keywords or {}).items()
            }
            return functools.partial(
                isolated_function, *isolated_args, **isolated_keywords
            )
        try:
            isolated = copy.deepcopy(value)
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

    @classmethod
    def _copy_pandas_isolated(cls, value: Any, pd: Any) -> Any:
        memo: dict[int, Any] = {}
        if isinstance(value, pd.Series):
            if value.dtype == object:
                values = [copy.deepcopy(item, memo) for item in value.tolist()]
                index = copy.deepcopy(value.index, memo)
                return pd.Series(values, index=index, name=value.name, dtype=object)
            return value.copy(deep=True)
        if isinstance(value, pd.DataFrame):
            result = value.copy(deep=True)
            for column_index in range(result.shape[1]):
                column = result.iloc[:, column_index]
                if column.dtype == object:
                    values = [copy.deepcopy(item, memo) for item in column.tolist()]
                    result.isetitem(
                        column_index,
                        pd.Series(values, index=result.index, dtype=object),
                    )
            if getattr(result.index, "dtype", None) == object:
                result.index = copy.deepcopy(result.index, memo)
            return result
        return copy.deepcopy(value, memo)

    @classmethod
    def _isolate_constant_value(
        cls, value: Any, *, variable_name: str | None = None
    ) -> Any:
        if cls._is_immutable_value(value):
            return value
        if isinstance(value, ArtifactRecord):
            return replace(value, metadata=copy.deepcopy(value.metadata))
        if isinstance(value, TorchStateArtifactRecord):
            return replace(value, metadata=copy.deepcopy(value.metadata))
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
                return isolate_study(value)
            except MemoryError:
                raise
            except Exception as exc:
                raise cls._constant_isolation_error(
                    variable_name,
                    f"Optuna Study could not be isolated: {type(exc).__name__}: {exc}",
                ) from exc
        if is_optuna_sampler(value):
            raise cls._constant_isolation_error(
                variable_name,
                "Optuna sampler state cannot be independently isolated",
            )
        try:
            import pandas as pd  # type: ignore

            if isinstance(value, (pd.DataFrame, pd.Series)):
                return cls._copy_pandas_isolated(value, pd)
        except ModuleNotFoundError:
            pass
        try:
            import numpy as np  # type: ignore

            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    return copy.deepcopy(value)
                return value.copy()
        except ModuleNotFoundError:
            pass
        try:
            import dask.dataframe as dd  # type: ignore

            if isinstance(value, (dd.DataFrame, dd.Series)):
                raise cls._constant_isolation_error(
                    variable_name,
                    "Dask collections cannot be independently isolated",
                )
        except ModuleNotFoundError:
            pass
        try:
            import torch  # type: ignore

            if isinstance(value, torch.Tensor):
                return value.detach().clone()
        except ModuleNotFoundError:
            pass
        if callable(value):
            return cls._isolate_callable(value, variable_name=variable_name)
        try:
            isolated = copy.deepcopy(value)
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
        return isolated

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
