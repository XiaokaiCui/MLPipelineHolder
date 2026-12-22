"""Argument resolution for registered functions and expressions."""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..core.constants import _MISSING
from ..core.models import (
    ArtifactRecord,
    CallableValueReference,
    DataclassValueReference,
    FunctionRegistration,
    ResolutionSource,
    RuntimeValueReference,
)
from ..exceptions import ResolutionError
from ..integrations.optuna.support import OPTUNA_STUDY_SERIALIZER
from .function_registry import callable_signature, default_map, effective_variadic_names


class ArgumentMixin:
    """Resolve function call arguments from overrides, outputs, config, and defaults."""

    if TYPE_CHECKING:
        logger: Any = None
        manual_values: dict[str, Any] = {}
        _constant_copy_policies: dict[str, bool] = {}
        config: Any = None
        artifact_store: Any = None
        strict_mode: bool = False
        parent_pipeline: Any = None

        def list_declared_outputs(self) -> set[str]: ...
        def has_visible_output(self, variable_name: str) -> bool: ...
        def get_value(self, variable_name: str) -> Any: ...
        def _materialize_stored_value(
            self,
            value: Any,
            placeholder_error: str,
        ) -> Any: ...
        def _get_unmaterialized_value(self, variable_name: str) -> Any: ...
        def _resolve_stored_terminal(self, value: Any) -> tuple[Any, Any]: ...
        def _select_node_at_or_below_priority(self, priority: int) -> Any: ...
        def _visible_outputs_before_priority(self, priority: float | None) -> dict[str, Any]: ...
        def _visible_manual_values_before_priority(self, priority: float | None) -> dict[str, Any]: ...
        def _visible_constant_owners_before_priority(
            self, priority: float | None
        ) -> dict[str, Any]: ...
        def _visible_value_origins_before_priority(
            self, priority: float | None
        ) -> dict[str, Any]: ...
        def _incoming_parent_value_origins(self) -> dict[str, Any]: ...
        def _ancestor_constant_owner(self, variable_name: str) -> Any | None: ...
        def _preserve_managed_study_provenance(self, source: Any, target: Any) -> None: ...
        def _log_selected_node(
            self,
            node: Any,
            *,
            operation: str,
            requested_priority: int | None,
        ) -> None: ...
        def _inspection_cached_value(
            self,
            input_name: str,
            *,
            artifact: ArtifactRecord | None,
            original: Any = None,
        ) -> Any: ...
        def _log_inspection_cache_hit(
            self,
            input_name: str,
            binding: Any,
            requested_priority: int | None,
        ) -> None: ...
        def _log_inspection_copy_nudge(
            self,
            input_name: str,
            value: Any,
            *,
            requested_priority: int | None,
        ) -> None: ...
        def _ancestor_manual_values(self) -> dict[str, Any]: ...
        def _ancestor_config_values(self) -> dict[str, Any]: ...
        def _config_has_field(self, config_obj: Any, field_name: str) -> bool: ...
        def _config_value(self, config_obj: Any, field_name: str) -> Any: ...
        def _get_stored_object_by_name(
            self,
            object_name: str,
            *,
            cache: bool,
            materialize: bool = True,
        ) -> Any: ...
        @staticmethod
        def _restore_callable_value(reference: CallableValueReference) -> Any: ...

    def _prepare_call_arguments(
        self,
        registration: FunctionRegistration,
        overrides: dict[str, Any],
        visible_outputs: dict[str, Any],
        parent_config: dict[str, Any] | None = None,
        block: Any | None = None,
        visible_constants: dict[str, Any] | None = None,
        visible_constant_owners: dict[str, Any] | None = None,
        visible_value_origins: dict[str, Any] | None = None,
        constant_context: Any | None = None,
    ) -> tuple[list[Any], dict[str, Any], list[str]]:
        defaults = default_map(registration.callable_obj)
        signature = callable_signature(registration.callable_obj)
        parameters = list(signature.parameters.values())
        strict_function_resolution = self.strict_mode and block is not None
        resolver_defaults = {} if strict_function_resolution else defaults
        declared_output_names = set(visible_outputs).union(self.list_declared_outputs())
        if block is not None:
            declared_output_names.update(block.declared_outputs())
        if block is not None and visible_constants is None:
            visible_constants = self._visible_manual_values_before_priority(
                block.execution_priority
            )
            visible_constant_owners = (
                self._visible_constant_owners_before_priority(block.execution_priority)
            )
        if block is not None and visible_value_origins is None:
            visible_value_origins = (
                self._visible_value_origins_before_priority(block.execution_priority)
            )
        var_pos_index = next(
            (
                index
                for index, parameter in enumerate(parameters)
                if parameter.kind == inspect.Parameter.VAR_POSITIONAL
            ),
            None,
        )
        positional_args: list[Any] = []
        keyword_args: dict[str, Any] = {}
        loaded_artifacts: list[str] = []
        effective_var_pos_name, effective_var_kw_name = effective_variadic_names(
            registration.callable_obj,
            var_pos_name=registration.var_pos_name,
            var_kw_name=registration.var_kw_name,
        )

        for index, parameter in enumerate(parameters):
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                input_name = effective_var_pos_name or parameter.name
                if block is not None and input_name in block.registered_args:
                    value = [
                        self._resolve_named_input(
                            item_name,
                            registration.function_name,
                            overrides,
                            visible_outputs,
                            parent_config,
                            resolver_defaults,
                            loaded_artifacts,
                            declared_output_names,
                            visible_constants=visible_constants,
                            visible_constant_owners=visible_constant_owners,
                            visible_value_origins=visible_value_origins,
                            constant_context=constant_context,
                        )
                        for item_name in block.registered_args[input_name].ordered_items
                    ]
                elif strict_function_resolution:
                    value = []
                else:
                    value = self._resolve_named_input(
                        input_name,
                        registration.function_name,
                        overrides,
                        visible_outputs,
                        parent_config,
                        defaults,
                        loaded_artifacts,
                        declared_output_names,
                        visible_constants=visible_constants,
                        visible_constant_owners=visible_constant_owners,
                        visible_value_origins=visible_value_origins,
                        constant_context=constant_context,
                        allow_missing=True,
                        missing_value=[],
                    )
                if not isinstance(value, (list, tuple)):
                    raise ResolutionError(
                        f"Variadic positional argument '{input_name}' for function '{registration.function_name}' must resolve to a list or tuple"
                    )
                positional_args.extend(value)
                continue

            if parameter.kind == inspect.Parameter.VAR_KEYWORD:
                input_name = effective_var_kw_name or parameter.name
                if block is not None and input_name in block.registered_kwargs:
                    value = {
                        key: self._resolve_named_input(
                            item_name,
                            registration.function_name,
                            overrides,
                            visible_outputs,
                            parent_config,
                            resolver_defaults,
                            loaded_artifacts,
                            declared_output_names,
                            visible_constants=visible_constants,
                            visible_constant_owners=visible_constant_owners,
                            visible_value_origins=visible_value_origins,
                            constant_context=constant_context,
                        )
                        for key, item_name in block.registered_kwargs[input_name].mapping_dct.items()
                    }
                elif strict_function_resolution:
                    value = {}
                else:
                    value = self._resolve_named_input(
                        input_name,
                        registration.function_name,
                        overrides,
                        visible_outputs,
                        parent_config,
                        defaults,
                        loaded_artifacts,
                        declared_output_names,
                        visible_constants=visible_constants,
                        visible_constant_owners=visible_constant_owners,
                        visible_value_origins=visible_value_origins,
                        constant_context=constant_context,
                        allow_missing=True,
                        missing_value={},
                    )
                if not isinstance(value, dict):
                    raise ResolutionError(
                        f"Variadic keyword argument '{input_name}' for function '{registration.function_name}' must resolve to a dict"
                    )
                overlap = set(value).intersection(keyword_args)
                if overlap:
                    raise ResolutionError(
                        f"Variadic keyword argument '{input_name}' conflicts with explicit arguments: {sorted(overlap)}"
                    )
                keyword_args.update(value)
                continue

            if parameter.name in registration.param_mapping:
                input_name = registration.param_mapping[parameter.name]
                if input_name is None:
                    value = None
                else:
                    value = self._resolve_named_input(
                        input_name,
                        registration.function_name,
                        overrides,
                        visible_outputs,
                        parent_config,
                        resolver_defaults,
                        loaded_artifacts,
                        declared_output_names,
                        visible_constants=visible_constants,
                        visible_constant_owners=visible_constant_owners,
                        visible_value_origins=visible_value_origins,
                        constant_context=constant_context,
                    )
            elif strict_function_resolution:
                if parameter.name == "logger":
                    value = self.logger
                elif parameter.default is not inspect.Parameter.empty:
                    value = parameter.default
                else:
                    raise ResolutionError(
                        f"Cannot resolve argument '{parameter.name}' for function "
                        f"'{registration.function_name}': strict mode requires an "
                        "explicit mapping or a callable default"
                    )
            else:
                input_name = parameter.name
                value = self._resolve_named_input(
                    input_name,
                    registration.function_name,
                    overrides,
                    visible_outputs,
                    parent_config,
                    resolver_defaults,
                    loaded_artifacts,
                    declared_output_names,
                    visible_constants=visible_constants,
                    visible_constant_owners=visible_constant_owners,
                    visible_value_origins=visible_value_origins,
                    constant_context=constant_context,
                )

            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY or (
                parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                and var_pos_index is not None
                and index < var_pos_index
            ):
                positional_args.append(value)
            else:
                keyword_args[parameter.name] = value
        return positional_args, keyword_args, loaded_artifacts

    def _resolve_named_input(
        self,
        input_name: str,
        function_name: str,
        overrides: dict[str, Any],
        visible_outputs: dict[str, Any],
        parent_config: dict[str, Any] | None,
        defaults: dict[str, Any],
        loaded_artifacts: list[str],
        declared_output_names: set[str],
        *,
        allow_missing: bool = False,
        missing_value: Any = None,
        include_root_storage: bool = False,
        cache_root_storage: bool = True,
        visible_constants: dict[str, Any] | None = None,
        visible_constant_owners: dict[str, Any] | None = None,
        visible_value_origins: dict[str, Any] | None = None,
        constant_context: Any | None = None,
        protect_constants: bool = True,
        materialize: bool = True,
    ) -> Any:
        value, _ = self._resolve_named_input_with_source(
            input_name,
            function_name,
            overrides,
            visible_outputs,
            parent_config,
            defaults,
            loaded_artifacts,
            declared_output_names,
            allow_missing=allow_missing,
            missing_value=missing_value,
            include_root_storage=include_root_storage,
            cache_root_storage=cache_root_storage,
            visible_constants=visible_constants,
            visible_constant_owners=visible_constant_owners,
            visible_value_origins=visible_value_origins,
            constant_context=constant_context,
            protect_constants=protect_constants,
            materialize=materialize,
        )
        return value

    def _resolve_named_input_with_source(
        self,
        input_name: str,
        function_name: str,
        overrides: dict[str, Any],
        visible_outputs: dict[str, Any],
        parent_config: dict[str, Any] | None,
        defaults: dict[str, Any],
        loaded_artifacts: list[str],
        declared_output_names: set[str],
        *,
        allow_missing: bool = False,
        missing_value: Any = None,
        include_root_storage: bool = False,
        cache_root_storage: bool = True,
        visible_constants: dict[str, Any] | None = None,
        visible_constant_owners: dict[str, Any] | None = None,
        visible_value_origins: dict[str, Any] | None = None,
        constant_context: Any | None = None,
        protect_constants: bool = True,
        same_node_previous_outputs: set[str] | None = None,
        materialize: bool = True,
    ) -> tuple[Any, ResolutionSource]:
        del declared_output_names
        constant_owner: Any | None = None
        if input_name == "logger":
            value = self.logger
            source = ResolutionSource(kind="logger", name="logger")
        elif input_name in overrides:
            value = overrides[input_name]
            source = ResolutionSource(kind="runtime_override", name=input_name)
        elif input_name in visible_outputs:
            value = visible_outputs[input_name]
            if visible_value_origins is not None:
                origin_owner = visible_value_origins.get(input_name)
                if origin_owner is not None:
                    constant_owner = origin_owner
            source = ResolutionSource(
                kind="pipeline_output",
                name=input_name,
                same_node_previous_output=input_name
                in (same_node_previous_outputs or set()),
            )
        elif visible_constants is not None and input_name in visible_constants:
            value = visible_constants[input_name]
            constant_owner = (
                visible_constant_owners.get(input_name)
                if visible_constant_owners is not None
                else None
            )
            if constant_owner is None:
                constant_owner = self._visible_constant_owners_before_priority(None).get(
                    input_name
                )
            source = ResolutionSource(kind="constant", name=input_name)
        elif input_name in self.manual_values:
            value = self.manual_values[input_name]
            constant_owner = self
            source = ResolutionSource(kind="constant", name=input_name)
        elif input_name in self._ancestor_manual_values():
            value = self._ancestor_manual_values()[input_name]
            constant_owner = self._ancestor_constant_owner(input_name)
            source = ResolutionSource(kind="constant", name=input_name)
        elif self._config_has_field(self.config, input_name):
            value = self._config_value(self.config, input_name)
            source = ResolutionSource(kind="config", name=input_name)
        elif parent_config and input_name in parent_config:
            value = parent_config[input_name]
            source = ResolutionSource(kind="config", name=input_name)
        elif input_name in defaults:
            value = defaults[input_name]
            source = ResolutionSource(kind="function_default", name=input_name)
        elif include_root_storage and self.parent_pipeline is None:
            value = self._get_stored_object_by_name(
                input_name,
                cache=cache_root_storage,
                materialize=materialize,
            )
            source = ResolutionSource(kind="storage", name=input_name, materialized=True)
        elif allow_missing:
            value = missing_value
            source = ResolutionSource(kind="missing", name=input_name)
        else:
            raise ResolutionError(
                f"Cannot resolve argument '{input_name}' for function '{function_name}'"
            )

        constant_policy = False
        if constant_owner is not None:
            constant_policy = bool(
                constant_owner._constant_copy_policies.get(input_name, False)
            )
            if (
                constant_policy
                and protect_constants
                and materialize
                and constant_context is not None
            ):
                cached_constant = constant_context.get_cached(
                    constant_owner, input_name
                )
                if cached_constant is not _MISSING:
                    return cached_constant, source

        raw_value = value
        if isinstance(value, ArtifactRecord):
            if materialize:
                value = self.artifact_store.load(value)
                loaded_artifacts.append(input_name)
                source = replace(source, materialized=True)
        if isinstance(value, CallableValueReference):
            if materialize:
                value = self._restore_callable_value(value)
                source = replace(source, materialized=True)
        if isinstance(value, (RuntimeValueReference, DataclassValueReference)):
            raise ResolutionError(
                f"Cannot resolve argument '{input_name}' for function '{function_name}': "
                f"the value was saved as a placeholder ({value.reason}) and cannot be restored; "
                "recreate or reset the value before running"
            )
        if constant_owner is not None and protect_constants and materialize:
            if not constant_policy:
                if constant_context is not None:
                    constant_context.record_shared(constant_owner, input_name)
            else:
                already_isolated = (
                    isinstance(raw_value, ArtifactRecord)
                    and raw_value.serializer != OPTUNA_STUDY_SERIALIZER
                )
                original_value = value
                if constant_context is not None:
                    value = constant_context.isolate(
                        constant_owner,
                        input_name,
                        value,
                        already_isolated=already_isolated,
                    )
                elif not already_isolated:
                    value = constant_owner._isolate_constant_value(
                        value, variable_name=input_name
                    )
                constant_owner._preserve_managed_study_provenance(
                    original_value, value
                )
        return value, source

    def _resolve_investigation_input(
        self,
        input_name: str,
        function_name: str,
        *,
        visible_outputs: dict[str, Any] | None = None,
        requested_priority: int | None = None,
    ) -> Any:
        owner, value, source = self._resolve_unmaterialized_investigation_input(
            input_name,
            function_name,
            visible_outputs=visible_outputs,
        )
        if isinstance(value, ArtifactRecord):
            cached = self._inspection_cached_value(input_name, artifact=value)
        else:
            cached = self._inspection_cached_value(
                input_name,
                artifact=None,
                original=value,
            )
        if cached is not _MISSING:
            cached_value, binding = cached
            self._log_inspection_cache_hit(
                input_name,
                binding,
                requested_priority,
            )
            return cached_value
        self._log_inspection_copy_nudge(
            input_name,
            value,
            requested_priority=requested_priority,
        )
        if source.kind == "storage":
            return self._get_stored_object_by_name(
                input_name,
                cache=False,
            )
        return owner._materialize_stored_value(
            value,
            f"Cannot inspect value '{input_name}': it was saved as a placeholder "
            f"({value.reason}) and cannot be restored"
            if isinstance(value, (RuntimeValueReference, DataclassValueReference))
            else "",
        )

    def _resolve_investigation_copy_target(
        self,
        input_name: str,
        *,
        priority: int | None = None,
    ) -> tuple[Any, Any, ResolutionSource]:
        visible_outputs: dict[str, Any] | None = None
        if priority is not None:
            selected = self._select_node_at_or_below_priority(priority)
            self._log_selected_node(
                selected,
                operation="copy_for_inspection",
                requested_priority=priority,
            )
            visible_outputs = self._visible_outputs_before_priority(
                selected.execution_priority
            )
        return self._resolve_unmaterialized_investigation_input(
            input_name,
            "copy_for_inspection",
            visible_outputs=visible_outputs,
        )

    def _resolve_unmaterialized_investigation_input(
        self,
        input_name: str,
        function_name: str,
        *,
        visible_outputs: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, ResolutionSource]:
        if visible_outputs is None:
            resolved_outputs: dict[str, Any] = {}
            if self.has_visible_output(input_name):
                resolved_outputs[input_name] = self._get_unmaterialized_value(input_name)
        else:
            resolved_outputs = {}
            if input_name in visible_outputs:
                resolved_outputs[input_name] = visible_outputs[input_name]
        value, source = self._resolve_named_input_with_source(
            input_name,
            function_name,
            {},
            resolved_outputs,
            self._ancestor_config_values(),
            {},
            [],
            self.list_declared_outputs(),
            include_root_storage=True,
            cache_root_storage=False,
            materialize=False,
        )
        owner, terminal = self._resolve_stored_terminal(value)
        return owner, terminal, source
