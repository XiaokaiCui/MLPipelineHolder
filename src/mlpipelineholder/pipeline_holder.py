from __future__ import annotations

import ast
import builtins
import copy
import gc
import inspect
import math
import os
import pickle
import platform
import shutil
import sys
import warnings
from contextlib import ExitStack, redirect_stdout
from ctypes import CDLL
from dataclasses import dataclass, fields, is_dataclass
from datetime import UTC, datetime
from functools import partial
from importlib import import_module
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from threading import RLock
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4
from weakref import WeakKeyDictionary

from .persistence.artifacts.store import ArtifactStore
from .persistence.cleanup import (
    _collect_obsolete_artifact_entries,
    _collect_obsolete_child_dirs,
    _delete_saved_path,
    _referenced_payload_artifact_paths,
)
from .persistence.placeholder_recovery import PlaceholderRecoveryMixin
from .persistence.project_tree import ProjectTreeMixin
from .persistence.reconstruction import ReconstructionMixin
from .persistence.payloads import PayloadMixin
from .persistence.pickle_io import (
    _MissingMainClassPlaceholder,
    atomic_pickle_dump,
    load_pickle_with_missing_class_fallback,
    load_pipeline_metadata,
)
from .persistence.save_load import SaveLoadMixin
from .persistence.serialization import SerializationMixin
from .persistence.validation import (
    contains_missing_main_placeholder,
    contains_missing_placeholder_outside_config,
    replace_missing_runtime_payload_values,
    require_loaded_payload_keys,
    validate_function_payload_structure,
    validate_import_path_payload,
    validate_loaded_payload_placeholders,
    validate_loaded_payload_structure,
)
from .state.output_graph import OutputGraphMixin
from .state.values import ValueAccessMixin
from .state.visibility import VisibilityMixin
from .state.invalidation import InvalidationMixin
from .state.mutation import MutationMixin
from .state.storage import StorageMixin
from .exceptions import (
    ExecutionError,
    PersistenceError,
    RegistrationError,
    ResolutionError,
)
from .execution.arguments import ArgumentMixin
from .execution.context import ConstantInvocationContext, user_code_scope
from .execution.engine import EngineMixin
from .execution.inspection import (
    DEFAULT_INSPECTION_MEMORY_SAFETY_MARGIN,
    InspectionMixin,
    _release_native_allocators,
)
from .execution.function_registry import (
    _values_equal,
    callable_signature,
    default_map,
    resolve_callable,
)
from .execution.gate_block import GateBlock
from .execution.expression_runtime import ExpressionRuntimeMixin
from .execution.gate_cache import _GateStatusCache
from .execution.atom_registry import atom_pipeline_class
from .execution.registration import AtomRegistrationMixin, RegistrationMixin
from .presentation.print_capture import PrintCaptureMixin
from .state.topology import TopologyMixin
from .presentation.description import DescriptionMixin
from .presentation.graph import GraphMixin
from .presentation.logger import PipelineLogger
from .core.configuration import ConfigurationMixin
from .core.runtime_controls import RuntimeControlsMixin
from .core.reproducibility import ReproducibilityMixin
from .core.base import PipelineBase
from .core.constants import (
    _IMMUTABLE_TYPES,
    _MISSING,
    _RESERVED_BUILTIN_NAMES,
)
from .core.models import (
    ArtifactRecord,
    CallableValueReference,
    DataclassValueReference,
    ExpressionRegistration,
    FunctionRegistration,
    RunRecord,
    RuntimeCallableReference,
    RuntimeValueReference,
    TorchStateArtifactRecord,
)
from .core.naming import validate_execution_priority, validate_registration_name
from .persistence.object_storage import (
    StoredObjectRecord,
    create_record,
    metadata_frame,
    record_from_payload,
    resolve_record,
    validate_object_description,
    validate_object_name,
    warn_for_pickle_fallback,
)
from .integrations.optuna.api import OptunaStudy, StudyArtifactOptions
from .integrations.optuna.support import (
    OPTUNA_STUDIES_DB_NAME,
    is_optuna_sampler,
    is_optuna_study,
)
from .state.output_pointers import (
    OutputAddress,
    OutputPointer,
    PointerDestinationMissingError,
    PointerResolutionError,
    is_strictly_upstream,
    resolve_pointer_chain,
)
from .persistence.artifacts.serializers import choose_serializer
from .integrations.dataframe import stage_dask_dataframe_for_copy

if TYPE_CHECKING:
    from .execution.block import ExecutionBlock


class PipelineHolder(
    InvalidationMixin,
    MutationMixin,
    StorageMixin,
    ValueAccessMixin,
    VisibilityMixin,
    OutputGraphMixin,
    RegistrationMixin,
    AtomRegistrationMixin,
    DescriptionMixin,
    GraphMixin,
    EngineMixin,
    InspectionMixin,
    ArgumentMixin,
    SerializationMixin,
    SaveLoadMixin,
    PayloadMixin,
    PrintCaptureMixin,
    ConfigurationMixin,
    RuntimeControlsMixin,
    ReproducibilityMixin,
    ReconstructionMixin,
    PlaceholderRecoveryMixin,
    ExpressionRuntimeMixin,
    ProjectTreeMixin,
    TopologyMixin,
    PipelineBase,
):
    _is_atom: bool = False

    def __init__(
        self,
        registration_name: str,
        configuration: Any | None = None,
        local_folder_path: str | Path | None = None,
        execution_priority: float | None = None,
        memory_saving_mode: bool = False,
        memory_profile_logging: bool = False,
        pipeline_backup_directory: str | Path | None = None,
        log_traceback_to_file: bool = True,
        show_traceback_locals: bool = False,
        use_rich_traceback_console: bool = True,
        torch_load_weights_only: bool = False,
        strict_mode: bool = False,
        colourful_logs: bool = False,
        *,
        clean_directory: bool = False,
    ) -> None:
        self._initialize(
            registration_name=registration_name,
            configuration=configuration,
            local_folder_path=local_folder_path,
            execution_priority=execution_priority,
            memory_saving_mode=memory_saving_mode,
            memory_profile_logging=memory_profile_logging,
            pipeline_backup_directory=pipeline_backup_directory,
            log_traceback_to_file=log_traceback_to_file,
            show_traceback_locals=show_traceback_locals,
            use_rich_traceback_console=use_rich_traceback_console,
            torch_load_weights_only=torch_load_weights_only,
            strict_mode=strict_mode,
            colourful_logs=colourful_logs,
            clean_directory=clean_directory,
            allow_legacy_config_object=False,
            preserve_existing_log=True,
        )

    @classmethod
    def _construct_for_reconstruction(cls, **kwargs: Any) -> Any:
        pipeline = cls.__new__(cls)
        pipeline._initialize(
            **kwargs,
            clean_directory=False,
            allow_legacy_config_object=True,
            preserve_existing_log=True,
        )
        return pipeline

    def _initialize(
        self,
        registration_name: str,
        configuration: Any | None,
        local_folder_path: str | Path | None,
        execution_priority: float | None,
        memory_saving_mode: bool,
        memory_profile_logging: bool,
        pipeline_backup_directory: str | Path | None,
        log_traceback_to_file: bool,
        show_traceback_locals: bool,
        use_rich_traceback_console: bool,
        torch_load_weights_only: bool,
        strict_mode: bool,
        colourful_logs: bool,
        *,
        clean_directory: bool,
        allow_legacy_config_object: bool,
        preserve_existing_log: bool,
    ) -> None:
        self.registration_name = validate_registration_name(
            registration_name,
            owner_label="pipeline",
        )
        validate_execution_priority(execution_priority, owner_label="pipeline")
        self._config = {} if configuration is None else configuration
        self.execution_priority = execution_priority
        self.parent_pipeline: PipelineHolder | None = None
        self._temporary_root_handle: TemporaryDirectory[str] | None = None
        generated_temp_root = local_folder_path is None
        self.project_root = self._initial_project_root(
            registration_name,
            local_folder_path,
        )
        self.pipeline_backup_root = (
            None
            if pipeline_backup_directory is None
            else Path(pipeline_backup_directory)
        )
        try:
            if not allow_legacy_config_object:
                self._validate_config_reconstructable(self.config)
            self._validate_config_picklable(self.config)
            self._validate_builtin_name_conflicts_in_mapping(
                self._config_name_mapping(self.config),
                owner_label="configuration",
            )
            self._validate_backup_path_safety()
            if clean_directory and not generated_temp_root:
                self._prepare_project_directories()
            self.project_root.mkdir(parents=True, exist_ok=True)
            self.metadata_root = self.project_root / "metadata"
            self.metadata_root.mkdir(parents=True, exist_ok=True)
            self.colourful_logs = bool(colourful_logs)
            self.logger = PipelineLogger(
                self.metadata_root / "pipeline.log",
                log_traceback_to_file=log_traceback_to_file,
                show_traceback_locals=show_traceback_locals,
                use_rich_traceback_console=use_rich_traceback_console,
                colourful_logs=self.colourful_logs,
                truncate=not preserve_existing_log,
            )
            self.logger._pipeline = self
            self.print_capture_mode = "tee"
            self.memory_saving_mode = memory_saving_mode
            self.memory_profile_logging = memory_profile_logging
            self.torch_load_weights_only = bool(torch_load_weights_only)
            self._seed: int | None = None
            self._deterministic_torch = False
            self._clean_config_baseline = self._copy_definition_config(self._config)
            self._clean_constant_baseline: dict[str, dict[str, Any]] | None = None
            self._clean_baseline_error: str | None = None
            self._clean_baseline_retryable = False
            self._clean_baseline_attempts = 0
            self.strict_mode = bool(strict_mode)
            self._suppress_strict_validation = False
            self._invalidation_forbidden = False
            self.suppress_registration_advisories = False
            self.historical_result_log_path: str | None = None
            self._attached_result_history_override: list[str] | None = None
            self.expression_runtime_code: str | None = None
            self._expression_runtime_defined_names_cache: set[str] | None = None
            self._expression_runtime_namespace_cache: dict[str, Any] | None = None

            self.nodes: list[Any] = []
            self.nodes_by_name: dict[str, Any] = {}
            self.blocks: list[Any] = []
            self.blocks_by_name: dict[str, Any] = {}
            self.gate_block: GateBlock | None = None
            self.gate_cleanup_confirmation: bool = False
            self._gate_cleanup_predecided: bool | None = None
            self._overridden_outputs: dict[str, OutputAddress] = {}

            self.manual_values: dict[str, Any] = {}
            self._constant_copy_policies: dict[str, bool] = {}
            self._pending_shared_constant_accesses: set[str] = set()
            self.para_value_dict: dict[str, Any] = {}
            self.artifact_registry: dict[str, ArtifactRecord] = {}
            self.producer_outputs: dict[str, dict[str, Any]] = {}
            self._optuna_study_group_addresses: dict[str, set[OutputAddress]] = {}
            self._optuna_study_group_names: dict[str, tuple[str, str]] = {}
            self._optuna_study_provenance: WeakKeyDictionary[
                OptunaStudy,
                tuple[str, str],
            ] = WeakKeyDictionary()
            self.run_history: list[RunRecord] = []
            self._stored_objects: dict[str, StoredObjectRecord] = {}
            self._inspection_cache_bindings: dict[str, Any] = {}
            self._inspection_cache_entries: dict[Any, Any] = {}
            self._inspection_copy_skipped: dict[str, tuple[int, Any]] = {}
            self._inspection_cache_lock = RLock()
            self.artifact_store = ArtifactStore(self.project_root)
        except Exception:
            if generated_temp_root:
                try:
                    self._cleanup_temporary_root_handle()
                except Exception:
                    pass
            raise

    @property
    def config(self) -> Any:
        if getattr(self, "_is_atom", False) and self.parent_pipeline is not None:
            return self.parent_pipeline.config
        return self._config

    @config.setter
    def config(self, configuration: Any) -> None:
        self._require_owned_config()
        self._config = configuration

    @property
    def optuna_studies_db_path(self) -> Path:
        if getattr(self, "_is_atom", False):
            raise AttributeError("Atom pipelines do not own Optuna study storage")
        return self.project_root / OPTUNA_STUDIES_DB_NAME

    def _optuna_studies_db_path_for_storage(self) -> Path:
        current = self
        while current._is_atom and current.parent_pipeline is not None:
            current = current.parent_pipeline
        return current.optuna_studies_db_path

    def __del__(self) -> None:
        try:
            self._cleanup_temporary_root_handle()
        except Exception:
            pass

    def _initial_project_root(
        self,
        registration_name: str,
        local_folder_path: str | Path | None,
    ) -> Path:
        if local_folder_path is not None:
            return Path(local_folder_path)
        del registration_name
        self._temporary_root_handle = TemporaryDirectory(prefix="mlpipelineholder_")
        return Path(self._temporary_root_handle.name)

    def _cleanup_temporary_root_handle(self) -> None:
        if self._temporary_root_handle is None:
            return
        self._temporary_root_handle.cleanup()
        self._temporary_root_handle = None

    def __str__(self) -> str:
        return self.describe_pipeline()

    def __repr__(self) -> str:
        return self.describe_pipeline()

    def _create_execution_block(
        self, registration_name: str, execution_priority: float,
        *, exclude_self_outputs: list[str] | tuple[str, ...] | set[str] | frozenset[str] | None = None,
        description: str | None = None,
    ) -> Any:
        from .execution.block import ExecutionBlock

        return ExecutionBlock(
            self, registration_name, execution_priority,
            exclude_self_outputs=exclude_self_outputs, description=description,
        )

    @staticmethod
    def _is_execution_block(node: Any) -> bool:
        from .execution.block import ExecutionBlock

        return isinstance(node, ExecutionBlock)

    def _seal(self) -> None:
        """Finish node construction. AtomPipeline seals to lock its structure."""
        return

    def _assert_mutable(self, action: str) -> None:
        """Guard hook for node mutation. Sealed atoms override this to raise."""
        return

    def add_gate_block(
        self, function_or_path: Any, expected_value: Any = True, forced: bool = False
    ) -> Any:
        if self.gate_block is not None and not forced:
            self.logger.warning("Skipped gate block registration: gate block already exists")
            return None
        self.gate_block = GateBlock(self, function_or_path, expected_value=expected_value)
        if not self._invalidation_forbidden:
            self._invalidate_all_outputs()
        return self.gate_block

    def set_gate_block(
        self, function_or_path: Any, expected_value: Any = True, forced: bool = False
    ) -> Any:
        return self.add_gate_block(function_or_path, expected_value=expected_value, forced=forced)

    def get_block(self, block_name: str) -> Any:
        node = self.nodes_by_name.get(block_name)
        if node is None:
            raise RegistrationError(f"Block not registered: {block_name}")
        if isinstance(node, PipelineHolder):
            raise RegistrationError(f"Registered node '{block_name}' is a child pipeline, not a block")
        return node

    def set_node_description(self, node_name: str, description: str | None) -> None:
        """Update block or atom graph text without changing its execution state."""
        if description is not None and not isinstance(description, str):
            raise RegistrationError("description must be text or None")
        node = self._get_node_or_raise(node_name)
        if isinstance(node, PipelineHolder):
            if (
                not node._is_atom or len(node.nodes) != 1
                or not self._is_execution_block(node.nodes[0])
            ):
                raise RegistrationError(
                    f"Node '{node_name}' is not a block or atom pipeline"
                )
            node = node.nodes[0]
        node.description = description

    def get_child_pipeline(self, pipeline_name: str) -> "PipelineHolder":
        node = self.nodes_by_name.get(pipeline_name)
        if node is None:
            raise RegistrationError(f"Child pipeline not registered: {pipeline_name}")
        if not isinstance(node, PipelineHolder):
            raise RegistrationError(f"Registered node '{pipeline_name}' is a block, not a child pipeline")
        return node

    def list_child_pipeline_names(self) -> list[str]:
        return [
            node.registration_name
            for node in self._sorted_nodes()
            if isinstance(node, PipelineHolder)
        ]

    def reset_gate_block(self) -> None:
        if self.gate_block is None:
            return
        self.gate_block = None
        if not self._invalidation_forbidden:
            self._invalidate_all_outputs()

    def define_expression_runtime(self, code: str) -> None:
        code = self._normalize_expression_runtime_code(code)
        self._validate_expression_runtime_code(code)
        self.expression_runtime_code = code
        self._expression_runtime_defined_names_cache = None
        self._expression_runtime_namespace_cache = None
        try:
            self._build_expression_runtime_namespace()
        except PersistenceError as exc:
            self.clear_expression_runtime()
            raise RegistrationError(str(exc)) from exc

    def clear_expression_runtime(self) -> None:
        self.expression_runtime_code = None
        self._expression_runtime_defined_names_cache = None
        self._expression_runtime_namespace_cache = None

    def get_expression_runtime_code(self) -> str | None:
        owner = self._effective_expression_runtime_owner()
        if owner is None:
            return None
        return owner.expression_runtime_code

    def list_declared_outputs(self) -> set[str]:
        outputs: set[str] = set()
        for node in self.nodes:
            outputs.update(self._node_declared_outputs(node))
        return outputs

    def remove_block(self, block_name: str) -> None:
        if block_name not in self.blocks_by_name:
            raise RegistrationError(f"Block not registered: {block_name}")
        block = self.blocks_by_name.pop(block_name)
        self.blocks = [candidate for candidate in self.blocks if candidate is not block]
        self.nodes = [candidate for candidate in self.nodes if candidate is not block]
        self.nodes_by_name.pop(block_name, None)
        self._erase_node_outputs(block_name)
        if not self._invalidation_forbidden:
            self._invalidate_from_priority(block.execution_priority)
        if self.parent_pipeline is not None:
            self._resync_mirror_to_parent()

    @staticmethod
    def _load_pickle_with_missing_class_fallback(raw_bytes: bytes) -> Any:
        return load_pickle_with_missing_class_fallback(raw_bytes)

    @classmethod
    def _contains_missing_main_placeholder(cls, value: Any) -> bool:
        return contains_missing_main_placeholder(cls, value)

    @staticmethod
    def _is_missing_main_placeholder(value: Any) -> bool:
        return isinstance(value, _MissingMainClassPlaceholder) or (
            isinstance(value, type)
            and issubclass(value, _MissingMainClassPlaceholder)
        )

    @classmethod
    def _validate_loaded_payload_placeholders(cls, payload: dict[str, Any]) -> None:
        validate_loaded_payload_placeholders(cls, payload)

    @classmethod
    def _replace_missing_runtime_payload_values(
        cls,
        payload: Any,
        pipeline_path: tuple[str, ...] = (),
    ) -> list[str]:
        return replace_missing_runtime_payload_values(cls, payload, pipeline_path)

    @classmethod
    def _validate_loaded_payload_structure(cls, payload: Any) -> None:
        validate_loaded_payload_structure(cls, payload)

    @staticmethod
    def _require_loaded_payload_keys(
        payload: dict[str, Any],
        required_keys: tuple[str, ...],
        *,
        owner_label: str,
    ) -> None:
        require_loaded_payload_keys(payload, required_keys, owner_label=owner_label)

    @classmethod
    def _validate_function_payload_structure(
        cls,
        function_payload: Any,
        *,
        owner_label: str,
    ) -> None:
        validate_function_payload_structure(cls, function_payload, owner_label=owner_label)

    @classmethod
    def _validate_import_path_payload(cls, import_path: Any) -> None:
        validate_import_path_payload(import_path)

    @classmethod
    def _contains_missing_placeholder_outside_config(
        cls,
        value: Any,
        *,
        inside_config: bool = False,
    ) -> bool:
        return contains_missing_placeholder_outside_config(
            cls, value, inside_config=inside_config
        )

    def _validate_backup_path_safety(self) -> None:
        if self.pipeline_backup_root is None:
            return
        if self._paths_overlap(self.project_root, self.pipeline_backup_root):
            raise RegistrationError(
                f"Pipeline backup directory '{self.pipeline_backup_root}' must not overlap with pipeline directory '{self.project_root}'"
            )


    def _unresolvable_input_gate_off_reason(
        self,
        input_name: str,
        *,
        _gate_cache: _GateStatusCache | None = None,
    ) -> str:
        """Describe when an unresolvable input is only produced by gate-off blocks."""
        declaring_blocks = self._tree_declaring_blocks(input_name)
        if not declaring_blocks:
            return ""
        gated_labels = [
            f"'{node.registration_name}'"
            for pipeline, node in declaring_blocks
            if pipeline._pipeline_effectively_gated(_gate_cache=_gate_cache)
        ]
        if len(gated_labels) == len(declaring_blocks):
            return (
                f"; its only producer(s) {', '.join(gated_labels)} are gated off by config"
            )
        return ""

    def _tree_declaring_blocks(
        self,
        variable_name: str,
    ) -> list[tuple["PipelineHolder", Any]]:
        """Return ``(owning pipeline, block)`` pairs for every block declaring the name."""
        declaring: list[tuple["PipelineHolder", Any]] = []
        for node in self._sorted_nodes():
            if isinstance(node, PipelineHolder):
                if variable_name in node.list_declared_outputs():
                    declaring.extend(node._tree_declaring_blocks(variable_name))
            elif variable_name in node.declared_outputs():
                declaring.append((self, node))
        return declaring

    def _tree_find_declaring_node(self, variable_name: str) -> Any | None:
        """Find the first block declaring the name anywhere in the subtree."""
        for node in self._sorted_nodes():
            if isinstance(node, PipelineHolder):
                if variable_name in node.list_declared_outputs():
                    found = node._tree_find_declaring_node(variable_name)
                    if found is not None:
                        return found
            elif variable_name in node.declared_outputs():
                return node
        return None

    def _pipeline_gate_status(
        self,
        *,
        _gate_cache: _GateStatusCache | None = None,
    ) -> tuple[str, str | None]:
        """Classify this pipeline's gate chain as ``("pass" | "block" | "error", message)``.

        A successfully evaluated false gate blocks; a config-field gate whose
        value is ``None`` is treated as no blocking; any exception while
        evaluating a gate yields ``"error"`` with the exception text.

        When ``_gate_cache`` is given, each level's gate result is memoized on
        the level pipeline's identity plus a digest of the inputs its gate
        reads, so a gate runs at most once per unchanged input state during
        one recovery pass.
        """
        current: PipelineHolder | None = self
        while current is not None:
            gate = current.gate_block
            if gate is not None:
                status, message = self._gate_level_status(
                    current,
                    gate,
                    _gate_cache=_gate_cache,
                )
                if status in ("block", "error"):
                    return status, message
            current = current.parent_pipeline
        return "pass", None

    def _gate_level_status(
        self,
        pipeline: "PipelineHolder",
        gate: GateBlock,
        *,
        _gate_cache: _GateStatusCache | None,
    ) -> tuple[str, str | None]:
        """Evaluate (or reuse from the cache) one pipeline level's own gate."""
        if _gate_cache is None:
            return self._evaluate_gate_level(pipeline, gate)
        input_snapshot = pipeline._gate_level_input_digest()
        if input_snapshot is None:
            return self._evaluate_gate_level(pipeline, gate)
        cache_key = id(pipeline)
        cached = _gate_cache._levels.get(cache_key)
        if cached is not None and _values_equal(cached[0], input_snapshot):
            return cached[1]
        result = self._evaluate_gate_level(pipeline, gate)
        _gate_cache._levels[cache_key] = (input_snapshot, result)
        return result

    def _evaluate_gate_level(
        self,
        pipeline: "PipelineHolder",
        gate: GateBlock,
    ) -> tuple[str, str | None]:
        gate_origins = pipeline._incoming_parent_value_origins()
        if gate.config_field_name is not None:
            try:
                visible_constants = pipeline._visible_manual_values_before_priority(None)
                visible_constant_owners = (
                    pipeline._visible_constant_owners_before_priority(None)
                )
                visible_value_origins = gate_origins
                constant_context = ConstantInvocationContext()
                value = pipeline._resolve_named_input(
                    gate.config_field_name,
                    gate.registration.function_name,
                    {},
                    pipeline._incoming_parent_outputs(),
                    pipeline._ancestor_config_values(),
                    {},
                    [],
                    set(pipeline._incoming_parent_outputs()).union(
                        pipeline.list_declared_outputs()
                    ),
                    visible_constants=visible_constants,
                    visible_constant_owners=visible_constant_owners,
                    visible_value_origins=visible_value_origins,
                    constant_context=constant_context,
                )
                if value is None:
                    return "pass", None
                constant_context.mark_exposed()
                with user_code_scope("execution"):
                    if value == gate.expected_value:
                        return "pass", None
                return "block", None
            except Exception as exc:
                return "error", f"{type(exc).__name__}: {exc}"
        try:
            gate_passes = gate.evaluate(
                {},
                pipeline._incoming_parent_outputs(),
                pipeline._ancestor_config_values(),
                visible_value_origins=gate_origins,
            )
        except Exception as exc:
            return "error", f"{type(exc).__name__}: {exc}"
        if gate_passes:
            return "pass", None
        return "block", None

    def _pipeline_effectively_gated(
        self,
        *,
        _gate_cache: _GateStatusCache | None = None,
    ) -> bool:
        """True when this pipeline or any ancestor gate blocks or fails to evaluate."""
        status, _ = self._pipeline_gate_status(_gate_cache=_gate_cache)
        return status in ("block", "error")

    def _recovery_upstream_outputs(
        self,
        *,
        _gate_cache: _GateStatusCache | None = None,
    ) -> dict[str, Any]:
        """Parent outputs visible to this pipeline, excluding gate-off producers."""
        if self.parent_pipeline is None or self.execution_priority is None:
            return {}
        return self.parent_pipeline._recovery_visible_outputs_before_priority(
            self.execution_priority,
            _gate_cache=_gate_cache,
        )

    def _recovery_visible_outputs_before_priority(
        self,
        priority: float | None,
        upstream_outputs: dict[str, Any] | None = None,
        *,
        _gate_cache: _GateStatusCache | None = None,
    ) -> dict[str, Any]:
        """Visible outputs for placeholder recovery, ignoring gate-off producers.

        A same-name output produced by a non-gated block is used in place of an
        identical output declared by a gate-off block, regardless of whether the
        alternative sits upstream or downstream of the gate-off block (point 4).
        """
        visible = dict(
            upstream_outputs
            if upstream_outputs is not None
            else self._recovery_upstream_outputs(_gate_cache=_gate_cache)
        )
        visible.update(self.manual_values)
        if priority is None:
            return visible
        for node in self._sorted_nodes():
            if node.execution_priority >= priority:
                break
            if isinstance(node, PipelineHolder):
                if node._pipeline_effectively_gated(_gate_cache=_gate_cache):
                    continue
                visible.update(node.para_value_dict)
            else:
                visible.update(self.producer_outputs.get(node.registration_name, {}))
        return visible

    def _warn_placeholder_unrecoverable(
        self,
        placeholder_names: list[str],
        reason: str,
        *,
        verbose: bool,
    ) -> None:
        if not verbose:
            return
        self.logger.warning(
            f"Placeholder output(s) '{', '.join(sorted(placeholder_names))}' are not "
            f"recoverable at load: {reason}; they remain placeholders and raise "
            "ResolutionError when read"
        )

    def _node_overridden_outputs(self, node: Any) -> dict[str, OutputAddress]:
        if isinstance(node, PipelineHolder):
            return dict(node._overridden_outputs)
        overrides: dict[str, OutputAddress] = {}
        for registration in node.functions:
            overrides.update(registration.overridden_outputs)
        return overrides

    def _confirm_gate_cleanup(self, mode: str) -> bool:
        gate_label = (
            self.gate_block.config_field_name
            if self.gate_block is not None and self.gate_block.config_field_name is not None
            else (
                self.gate_block.registration.function_name
                if self.gate_block is not None
                else "?"
            )
        )
        affected = sorted(
            {
                output_name
                for outputs in self.producer_outputs.values()
                for output_name in outputs
            }
            | set(self.artifact_registry)
        )
        reason = (
            f"Gate '{gate_label}' did not pass for {mode}, so the run is skipped. "
            f"Cleaning up would invalidate {len(affected)} produced value(s) "
            f"({', '.join(affected) if affected else 'none'}) and delete their disk artifacts; "
            "downstream blocks and child pipelines consuming them would then receive None. "
            "Type 'yes' or 'y' to clean up, anything else keeps the current values (non-destructive): "
        )
        answer = input(reason).strip().lower()
        return answer in {"yes", "y"}

    def _gate_skip_without_cleanup(
        self,
        mode: str,
        overrides: dict[str, Any] | None,
        base_visible: dict[str, Any],
        parent_config: Any | None,
        base_origins: dict[str, Any] | None = None,
    ) -> bool:
        """Return True when the gate fails and cleanup was declined.

        Runs before any output invalidation so a declined confirmation leaves the
        current values and artifacts untouched.
        """
        if not self.gate_cleanup_confirmation:
            return False
        if self.gate_block is None:
            return False
        if not (self.producer_outputs or self.artifact_registry):
            return False
        if self.gate_block.evaluate(
            overrides or {},
            base_visible,
            parent_config,
            visible_value_origins=base_origins,
        ):
            return False
        self._gate_cleanup_predecided = self._confirm_gate_cleanup(mode)
        return not self._gate_cleanup_predecided

    def _build_skipped_run_record(self, mode: str) -> RunRecord:
        run_id = uuid4().hex
        run_record = RunRecord(
            run_id=run_id,
            mode=mode,
            executed_blocks=[],
            started_at=datetime.now(UTC).isoformat(),
        )
        run_record.status = "skipped"
        run_record.finished_at = datetime.now(UTC).isoformat()
        self.run_history.append(run_record)
        self.logger.warning(
            f"Skipped {mode} with run_id={run_id} without cleanup (cleanup declined)"
        )
        return run_record

    def _register_node(self, node: Any) -> None:
        if self.nodes_by_name.get(node.registration_name) is node:
            return
        self._validate_node_registration(node, node.execution_priority)
        self.nodes.append(node)
        self.nodes_by_name[node.registration_name] = node
        if not isinstance(node, PipelineHolder):
            self.blocks.append(node)
            self.blocks_by_name[node.registration_name] = node

    def _validate_output_names_against_config(self, output_names: list[str]) -> None:
        if not output_names:
            return
        self._validate_builtin_name_conflicts_in_mapping(
            {output_name: None for output_name in output_names},
            owner_label="pipeline value",
        )
        conflicts = set(output_names).intersection(self._visible_config_names())
        if conflicts:
            raise RegistrationError(
                f"Output names conflict with visible configuration fields: {sorted(conflicts)}"
            )
        constant_conflicts = set(output_names).intersection(self._tree_constant_names())
        if constant_conflicts:
            raise RegistrationError(
                f"Output names conflict with pipeline constants: {sorted(constant_conflicts)}"
            )

    def _registration_conflicts(self, node: Any, execution_priority: float | None) -> list[Any]:
        conflicts: list[Any] = []
        existing = self.nodes_by_name.get(node.registration_name)
        if existing is not None and existing is not node:
            conflicts.append(existing)
        for existing_node in self.nodes:
            if existing_node is node or existing_node in conflicts:
                continue
            if existing_node.execution_priority == execution_priority:
                conflicts.append(existing_node)
        return conflicts

    def _priority_group(self, execution_priority: float | None) -> int:
        if execution_priority is None:
            return -1
        return int(execution_priority)

    def inspect_node(
        self,
        *,
        node_name: str | None = None,
        priority: int | float | None = None,
        function_name: str | None = None,
        overrides: dict[str, Any] | None = None,
        strict_mode: bool | None = None,
        resolve_only: bool = False,
        allow_mutable_objects: bool = True,
        memory_safety_margin: float = DEFAULT_INSPECTION_MEMORY_SAFETY_MARGIN,
    ) -> Any:
        """Inspect one immediate block or atom selected by name or exact priority."""
        if node_name is None and priority is None:
            raise ValueError("node_name or priority must be provided")
        if node_name is not None and (
            not isinstance(node_name, str) or not node_name.strip()
        ):
            raise ValueError("node_name must be a non-empty string")
        selected_by_name = (
            None if node_name is None else self.nodes_by_name.get(node_name)
        )
        if node_name is not None and selected_by_name is None:
            raise ResolutionError(
                f"Unknown immediate child node '{node_name}' in pipeline "
                f"'{self.registration_name}'"
            )

        selected_by_priority: Any = None
        if priority is not None:
            if (
                isinstance(priority, bool)
                or not isinstance(priority, (int, float))
                or not math.isfinite(float(priority))
            ):
                raise TypeError("priority must be a finite integer or float")
            matches = [
                node
                for node in self.nodes
                if node.execution_priority == priority
            ]
            if not matches:
                raise ResolutionError(
                    f"No immediate node has exact priority {priority} in pipeline "
                    f"'{self.registration_name}'"
                )
            if len(matches) > 1:
                raise ResolutionError(
                    f"Multiple immediate nodes have exact priority {priority}; "
                    "select one by node_name"
                )
            selected_by_priority = matches[0]

        if (
            selected_by_name is not None
            and selected_by_priority is not None
            and selected_by_name is not selected_by_priority
        ):
            raise ResolutionError(
                f"node_name '{node_name}' and priority {priority} select different nodes"
            )
        selected: Any = (
            selected_by_name
            if selected_by_name is not None
            else selected_by_priority
        )
        if selected is None:
            raise ResolutionError("Cannot select an inspection node")
        if isinstance(selected, PipelineHolder) and not selected._is_atom:
            raise RegistrationError(
                f"Node '{selected.registration_name}' is an ordinary child pipeline; "
                "call inspect_node() on that child pipeline instead"
            )
        inspection_target: Any = selected
        return inspection_target.inspect(
            function_name=function_name,
            overrides=overrides,
            strict_mode=strict_mode,
            resolve_only=resolve_only,
            allow_mutable_objects=allow_mutable_objects,
            memory_safety_margin=memory_safety_margin,
        )

    def _select_node_registrations(
        self,
        path_parts: tuple[str, ...],
        function_name: str | None,
    ) -> tuple[
        "PipelineHolder",
        Any,
        Any,
        list[FunctionRegistration | ExpressionRegistration],
    ]:
        if not path_parts:
            raise ValueError("At least one node path component must be provided")
        if any(not isinstance(part, str) or not part.strip() for part in path_parts):
            raise ValueError("Node path components must be non-empty strings")
        if function_name is not None and (
            not isinstance(function_name, str) or not function_name.strip()
        ):
            raise ValueError("function_name must be a non-empty string or None")

        owner, node = self._resolve_target_path(path_parts)
        path_label = owner.qualified_node_name(node.registration_name)
        if isinstance(node, PipelineHolder):
            if not node._is_atom:
                raise ResolutionError(
                    f"Node '{path_label}' is an ordinary child pipeline; "
                    "select a block or atom within it"
                )
            if len(node.nodes) != 1 or isinstance(node.nodes[0], PipelineBase):
                raise ResolutionError(
                    f"Atom '{path_label}' does not have one internal block with "
                    "unambiguous function output ownership"
                )
            block = node.nodes[0]
        else:
            block = node

        registrations: list[FunctionRegistration | ExpressionRegistration] = [
            registration
            for registration in block.functions
            if function_name is None or registration.function_name == function_name
        ]
        if function_name is not None and not registrations:
            raise ResolutionError(
                f"Node '{path_label}' has no function named '{function_name}'"
            )
        names: set[str] = set()
        for registration in registrations:
            if registration.function_name in names:
                raise ResolutionError(
                    f"Node '{path_label}' has multiple registrations named "
                    f"'{registration.function_name}'; function output/input grouping "
                    "would be ambiguous"
                )
            names.add(registration.function_name)
        return owner, node, block, registrations

    def get_node_outputs(
        self,
        *path_parts: str,
        function_name: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Group currently retained, materialized node outputs by function name."""
        owner, node, block, registrations = self._select_node_registrations(
            path_parts, function_name
        )
        if isinstance(node, PipelineHolder):
            holder = node
            outputs = node.producer_outputs.get(block.registration_name, {})
        else:
            holder = owner
            outputs = owner.producer_outputs.get(node.registration_name, {})

        declarations: dict[str, int] = {}
        for registration in block.functions:
            names = (
                registration.output_names
                if isinstance(registration, ExpressionRegistration)
                else registration.produced_output_names
            )
            for name in names:
                declarations[name] = declarations.get(name, 0) + 1
        for registration in registrations:
            names = (
                registration.output_names
                if isinstance(registration, ExpressionRegistration)
                else registration.produced_output_names
            )
            for name in names:
                if name in outputs and declarations[name] > 1:
                    raise ResolutionError(
                        f"Output '{name}' in node "
                        f"'{owner.qualified_node_name(node.registration_name)}' "
                        "is declared by multiple functions and its producer "
                        "cannot be identified"
                    )

        grouped: dict[str, dict[str, Any]] = {}
        for registration in registrations:
            values: dict[str, Any] = {}
            names = (
                registration.output_names
                if isinstance(registration, ExpressionRegistration)
                else registration.produced_output_names
            )
            for name in names:
                if name not in outputs:
                    continue
                value = outputs[name]
                values[name] = holder._materialize_stored_value(
                    value,
                    f"Cannot get node output '{node.registration_name}.{name}': "
                    f"it was saved as a placeholder ({value.reason}) and cannot "
                    "be restored"
                    if isinstance(value, (RuntimeValueReference, DataclassValueReference))
                    else "",
                )
            grouped[registration.function_name] = values
        return grouped

    def get_node_inputs(
        self,
        *path_parts: str,
        function_name: str | None = None,
        overrides: dict[str, Any] | None = None,
        strict_mode: bool | None = None,
        allow_mutable_objects: bool = True,
        memory_safety_margin: float = DEFAULT_INSPECTION_MEMORY_SAFETY_MARGIN,
    ) -> dict[str, dict[str, Any]]:
        """Group currently resolved node arguments by original parameter name."""
        owner, node, block, registrations = self._select_node_registrations(
            path_parts, function_name
        )
        if overrides and len(registrations) > 1:
            raise ResolutionError(
                "Non-empty overrides for a multi-function node require function_name"
            )
        grouped: dict[str, dict[str, Any]] = {}
        for registration in registrations:
            try:
                if isinstance(node, PipelineHolder):
                    inspection_target: Any = node
                    resolved = inspection_target.inspect(
                        function_name=registration.function_name,
                        overrides=overrides,
                        strict_mode=strict_mode,
                        resolve_only=True,
                        allow_mutable_objects=allow_mutable_objects,
                        memory_safety_margin=memory_safety_margin,
                    )
                else:
                    resolved = block._inspect_registration(
                        function_name=registration.function_name,
                        overrides=overrides,
                        strict_mode=strict_mode,
                        resolve_only=True,
                        allow_mutable_objects=allow_mutable_objects,
                        memory_safety_margin=memory_safety_margin,
                        node_name=node.registration_name,
                    )
            except ResolutionError as exc:
                raise ResolutionError(
                    f"Cannot resolve inputs for function "
                    f"'{registration.function_name}' in node "
                    f"'{owner.qualified_node_name(node.registration_name)}': {exc}"
                ) from exc
            grouped[registration.function_name] = resolved.arguments
        return grouped

    @staticmethod
    def _validate_integer_priority(priority: Any) -> int:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(
                "priority must be an integer priority group, not an exact node priority"
            )
        return priority

    def _select_node_at_or_below_priority(self, priority: int) -> Any:
        requested_priority = self._validate_integer_priority(priority)
        groups: dict[int, list[Any]] = {}
        for node in self._sorted_nodes():
            integer_priority = self._priority_group(node.execution_priority)
            if integer_priority <= requested_priority:
                groups.setdefault(integer_priority, []).append(node)
        for integer_priority in sorted(groups, reverse=True):
            selected = self._select_executable_node_in_group(groups[integer_priority])
            if selected is not None:
                return selected
        raise ResolutionError(
            f"No selectable node exists at or below priority {requested_priority} "
            f"in pipeline '{self.registration_name}'"
        )

    def _log_selected_node(
        self,
        node: Any,
        *,
        operation: str,
        requested_priority: int | None,
    ) -> None:
        requested = (
            f" requested priority {requested_priority}"
            if requested_priority is not None
            else ""
        )
        self.logger.info(
            f"Selected node '{node.registration_name}' at priority "
            f"{node.execution_priority} for {operation}{requested}"
        )

    def _select_executable_node_in_group(self, nodes: list[Any]) -> Any:
        for node in sorted(nodes, key=lambda item: (item.execution_priority, item.registration_name)):
            if isinstance(node, PipelineHolder):
                if node.gate_block is None:
                    return node
                try:
                    should_run = node.gate_block.evaluate(
                        {},
                        self._visible_outputs_before_priority(node.execution_priority),
                        self.config_as_dict(),
                        visible_value_origins=self._visible_value_origins_before_priority(
                            node.execution_priority
                        ),
                    )
                except Exception:
                    return node
                if should_run:
                    return node
                continue
            return node
        return None

    def _raise_on_priority_conflict_with_different_name(
        self,
        registration_name: str,
        execution_priority: float | None,
        conflicts: list[Any],
    ) -> None:
        for node in conflicts:
            if (
                node.execution_priority == execution_priority
                and node.registration_name != registration_name
            ):
                raise RegistrationError(
                    f"Execution priority {execution_priority} is already used by '{node.registration_name}'"
                )

    def _replace_conflicting_nodes(self, nodes: list[Any]) -> None:
        if not nodes:
            return
        earliest_priority = min(
            node.execution_priority for node in nodes if node.execution_priority is not None
        )
        for node in nodes:
            self._erase_node_outputs(node.registration_name)
            if isinstance(node, PipelineHolder):
                node._invalidate_all_outputs()
            self._remove_registered_node(node)
        if not self._invalidation_forbidden:
            self._invalidate_from_priority(earliest_priority)
        if self.parent_pipeline is not None:
            self._resync_mirror_to_parent()

    def _remove_registered_node(self, node: Any) -> None:
        self.nodes = [candidate for candidate in self.nodes if candidate is not node]
        self.nodes_by_name.pop(node.registration_name, None)
        if not isinstance(node, PipelineHolder):
            self.blocks = [candidate for candidate in self.blocks if candidate is not node]
            self.blocks_by_name.pop(node.registration_name, None)

    def _validate_node_registration(self, node: Any, execution_priority: float | None) -> None:
        existing = self.nodes_by_name.get(node.registration_name)
        if existing is not None and existing is not node:
            raise RegistrationError(f"Node already registered: {node.registration_name}")
        for existing_node in self.nodes:
            if existing_node is node:
                return
            if existing_node.execution_priority == execution_priority:
                raise RegistrationError(
                    f"Execution priority already registered: {execution_priority}"
                )

    def _validate_related_pipeline_names(self, candidate: "PipelineHolder") -> None:
        candidate_pipelines = list(candidate._iter_attached_pipelines())
        candidate_names = [pipeline.registration_name for pipeline in candidate_pipelines]
        duplicates = sorted(
            {
                name
                for name in candidate_names
                if candidate_names.count(name) > 1
            }
        )
        if duplicates:
            raise RegistrationError(
                f"Pipeline names must be unique inside the attached subtree: {duplicates}"
            )

        candidate_ids = {id(pipeline) for pipeline in candidate_pipelines}
        related_names = {
            pipeline.registration_name
            for pipeline in self._root_pipeline()._iter_attached_pipelines()
            if id(pipeline) not in candidate_ids
        }
        overlap = sorted(set(candidate_names).intersection(related_names))
        if overlap:
            raise RegistrationError(
                f"Pipeline names must be unique across the related pipeline tree: {overlap}"
            )

    def _tree_produced_value_names(self) -> set[str]:
        names: set[str] = set()
        constants = self._tree_constant_names()
        for pipeline in self._root_pipeline()._iter_attached_pipelines():
            for outputs in pipeline.producer_outputs.values():
                for name in outputs:
                    if name not in constants:
                        names.add(name)
        return names

    def _get_node_or_raise(self, block_name: str) -> Any:
        node = self.nodes_by_name.get(block_name)
        if node is None:
            raise RegistrationError(f"Node not registered: {block_name}")
        return node

    def _resolve_target_path(self, path_parts: tuple[str, ...]) -> tuple["PipelineHolder", Any]:
        if not path_parts:
            raise RegistrationError("At least one target name must be provided")
        current: PipelineHolder = self
        for pipeline_name in path_parts[:-1]:
            current = current.get_child_pipeline(pipeline_name)
        return current, current._get_node_or_raise(path_parts[-1])

    def _run_nested_until_path(
        self,
        path_parts: tuple[str, ...],
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        child_name = path_parts[0]
        child_pipeline = self.get_child_pipeline(child_name)
        child_priority = child_pipeline.execution_priority
        if child_priority is None:
            raise RegistrationError(f"Child pipeline '{child_name}' has no priority")
        (
            self._invalidate_from_priority(self._sorted_nodes()[0].execution_priority)
            if self.nodes
            else None
        )
        selected = [
            candidate
            for candidate in self._sorted_nodes()
            if self._priority_group(candidate.execution_priority)
            < self._priority_group(child_priority)
        ]
        if selected:
            self._execute_nodes(
                selected,
                mode=f"run_until_parent:{child_name}",
                overrides=overrides,
                upstream_outputs=self._incoming_parent_outputs(),
                upstream_origins=self._incoming_parent_value_origins(),
                parent_config=self._ancestor_config_values(),
                sync_parent_on_completion=False,
            )
        return child_pipeline.run_until(*path_parts[1:], overrides=overrides)

    def _run_nested_from_path(
        self,
        path_parts: tuple[str, ...],
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        child_name = path_parts[0]
        child_pipeline = self.get_child_pipeline(child_name)
        child_priority = child_pipeline.execution_priority
        if child_priority is None:
            raise RegistrationError(f"Child pipeline '{child_name}' has no priority")
        self._invalidate_from_priority(
            child_priority,
            preserve_pipeline_state=child_pipeline,
        )
        child_run = child_pipeline.run_from(*path_parts[1:], overrides=overrides)
        self.producer_outputs[child_pipeline.registration_name] = {
            name: value
            for name, value in child_pipeline.para_value_dict.items()
            if name not in child_pipeline.manual_values
        }
        self._rebuild_visible_state(self._incoming_parent_outputs())
        downstream_nodes = [
            candidate
            for candidate in self._sorted_nodes()
            if candidate.execution_priority > child_priority
        ]
        if downstream_nodes:
            self._execute_nodes(
                downstream_nodes,
                mode=f"run_from_parent_tail:{child_name}",
                overrides=overrides,
                upstream_outputs=self._visible_outputs_before_priority(downstream_nodes[0].execution_priority),
                upstream_origins=self._visible_value_origins_before_priority(
                    downstream_nodes[0].execution_priority
                ),
                parent_config=self._ancestor_config_values(),
            )
        return child_run

    def _run_nested_block_path(
        self,
        path_parts: tuple[str, ...],
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        child_pipeline = self.get_child_pipeline(path_parts[0])
        record = child_pipeline.run_block(*path_parts[1:], overrides=overrides)
        # The selected node syncs its immediate parent's mirror. Propagate that
        # mirror and downstream invalidation through any remaining ancestors
        # without executing their earlier stages.
        self._sync_attached_outputs_to_parent()
        return record

    def _run_nested_until(
        self,
        child_pipeline: "PipelineHolder",
        target_name: str,
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        child_priority = child_pipeline.execution_priority
        if child_priority is None:
            raise RegistrationError(f"Child pipeline '{child_pipeline.registration_name}' has no priority")
        selected = [
            candidate
            for candidate in self._sorted_nodes()
            if self._priority_group(candidate.execution_priority)
            < self._priority_group(child_priority)
        ]
        if selected:
            self._execute_nodes(
                selected,
                mode=f"run_until_parent:{child_pipeline.registration_name}",
                overrides=overrides,
                upstream_outputs=self._incoming_parent_outputs(),
                upstream_origins=self._incoming_parent_value_origins(),
                parent_config=self._ancestor_config_values(),
                sync_parent_on_completion=False,
            )
        return child_pipeline.run_until(target_name, overrides=overrides)

    def _run_nested_from(
        self,
        child_pipeline: "PipelineHolder",
        target_name: str,
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        child_priority = child_pipeline.execution_priority
        if child_priority is None:
            raise RegistrationError(f"Child pipeline '{child_pipeline.registration_name}' has no priority")
        snapshot = self._snapshot_runtime_state()
        previous_outputs = snapshot[0].get(child_pipeline.registration_name, {})
        self._invalidate_from_priority(child_priority)
        return child_pipeline.run_from(target_name, overrides=overrides)

    def _run_nested_block(
        self,
        child_pipeline: "PipelineHolder",
        target_name: str,
        overrides: dict[str, Any] | None = None,
    ) -> RunRecord:
        record = child_pipeline.run_block(target_name, overrides=overrides)
        self._sync_attached_outputs_to_parent()
        return record

    def _materialize_previous_node_inputs(
        self,
        node: Any,
        previous_outputs: dict[str, Any],
        overrides: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if isinstance(node, PipelineBase):
            atom = cast(Any, node)
            excluded = (
                atom.nodes[0].exclude_self_outputs
                if atom._is_atom and atom.nodes
                else frozenset()
            )
        else:
            excluded = node.exclude_self_outputs
        materialized = {
            name: value for name, value in previous_outputs.items()
            if name not in excluded
        }
        required_outputs = self._required_input_names(node).intersection(
            self._node_declared_outputs(node)
        )
        required_outputs.difference_update(excluded)
        required_outputs.difference_update(overrides or {})
        for output_name in required_outputs:
            value = materialized.get(output_name)
            if isinstance(value, (ArtifactRecord, OutputPointer)):
                materialized[output_name] = self._materialize_stored_value(value, "")
        return materialized

    def _cleanup_block_memory(self, node_name: str) -> None:
        gc.collect()
        self._attempt_allocator_trim()
        # PyArrow keeps freed buffers in its own pool, which ``malloc_trim``
        # cannot reach; release it so per-node cleanup can actually lower
        # memory for dataframe workloads.
        _release_native_allocators()
        if self.memory_profile_logging:
            self._log_memory_profile(node_name, phase="after_cleanup")

    def _log_memory_profile(self, node_name: str, phase: str = "after_cleanup") -> None:
        try:
            import psutil  # type: ignore

            process = psutil.Process()
            rss_mb = process.memory_info().rss / (1024 * 1024)
            self.logger.info(f"memory {phase} {node_name}: rss={rss_mb:.2f}MB")
        except Exception:
            return

    def _attempt_allocator_trim(self) -> None:
        if platform.system() != "Linux":
            return
        try:
            libc = CDLL("libc.so.6")
            malloc_trim = getattr(libc, "malloc_trim", None)
            if malloc_trim is None:
                return
            malloc_trim(0)
        except Exception:
            return

    @staticmethod
    def _config_name_mapping(config_obj: Any) -> dict[str, Any]:
        if is_dataclass(config_obj) and not isinstance(config_obj, type):
            return SerializationMixin._config_object_as_dict(config_obj)
        if isinstance(config_obj, dict):
            return dict(config_obj)
        if hasattr(config_obj, "__dict__"):
            return dict(vars(config_obj))
        return {}

    @staticmethod
    def _validate_builtin_name_conflict(name: str, owner_label: str) -> None:
        if name in _RESERVED_BUILTIN_NAMES:
            raise RegistrationError(
                f"{owner_label.capitalize()} name '{name}' conflicts with a reserved Python builtin"
            )

    @classmethod
    def _validate_builtin_name_conflicts_in_mapping(
        cls,
        values: dict[str, Any],
        owner_label: str,
    ) -> None:
        for name in values:
            cls._validate_builtin_name_conflict(name, owner_label)

    @staticmethod
    def _validate_config_value_picklable(field_name: str, value: Any) -> None:
        if isinstance(value, (CallableValueReference, RuntimeValueReference, RuntimeCallableReference)):
            return
        try:
            pickle.dumps(value)
        except Exception as exc:
            raise RegistrationError(
                f"Config field '{field_name}' is not picklable ({type(value).__name__}: {exc}); "
                "use set_constant_value instead for values that cannot be persisted"
            ) from exc

    @staticmethod
    def _validate_config_reconstructable(config: Any) -> None:
        if isinstance(config, dict):
            return
        if is_dataclass(config) and not isinstance(config, type):
            field_names = set(config.__dataclass_fields__)
            offending: list[str] = []
            for cls in type(config).__mro__:
                if cls is object:
                    continue
                for name in vars(cls):
                    if name.startswith("__") or name in field_names:
                        continue
                    offending.append(name)
            if offending:
                raise RegistrationError(
                    f"Pipeline configuration dataclass '{type(config).__name__}' "
                    f"must be pure (fields only) so it can be reconstructed after "
                    f"save/load; found non-field member(s): {sorted(offending)}"
                )
            return
        raise RegistrationError(
            f"Pipeline configuration must be a dict or a pure dataclass instance "
            f"(fields only) so it can be reconstructed after save/load; got "
            f"{type(config).__name__}. Use a dict or define a @dataclass config."
        )

    @classmethod
    def _validate_config_picklable(cls, config: Any) -> None:
        if config is None:
            return
        if is_dataclass(config) and not isinstance(config, type):
            for name in config.__dataclass_fields__:
                cls._validate_config_value_picklable(name, getattr(config, name))
            if hasattr(config, "__dict__"):
                extra_names = set(vars(config)).difference(config.__dataclass_fields__)
                for name in extra_names:
                    cls._validate_config_value_picklable(name, getattr(config, name))
            return
        if isinstance(config, dict):
            for name, value in config.items():
                cls._validate_config_value_picklable(name, value)
            return
        if hasattr(config, "__dict__"):
            for name, value in vars(config).items():
                cls._validate_config_value_picklable(name, value)
            return
        cls._validate_config_value_picklable("configuration", config)

    def _set_config_value(self, field_name: str, value: Any) -> None:
        if is_dataclass(self.config) and not isinstance(self.config, type):
            setattr(self.config, field_name, value)
            return
        if isinstance(self.config, dict):
            self.config[field_name] = value
            return
        setattr(self.config, field_name, value)

    def _require_owned_config(self) -> None:
        if not getattr(self, "_is_atom", False):
            return
        parent_name = (
            "the parent pipeline"
            if self.parent_pipeline is None
            else f"parent pipeline '{self.parent_pipeline.registration_name}'"
        )
        raise RegistrationError(
            f"Atom pipeline '{self.registration_name}' does not own configuration; "
            f"call set_config(), set_configs(), update_config(), or update_configs() "
            f"on {parent_name}"
        )

    def _invalidate_from_priority(
        self,
        priority: float,
        include_target: bool = True,
        preserve_pipeline_state: PipelineHolder | None = None,
    ) -> None:
        if priority is None or self._invalidation_forbidden:
            return
        self._root_pipeline()._remember_optuna_study_groups()
        selected_nodes = [
            node
            for node in self._sorted_nodes()
            if node.execution_priority >= priority
            and (node.execution_priority != priority or include_target)
        ]
        slots = self._public_output_slots()
        invalidated = {
            OutputAddress(self.registration_name, node.registration_name, output_name)
            for node in selected_nodes
            for output_name in self.producer_outputs.get(
                node.registration_name,
                {},
            )
        }
        self._prepare_pointer_removal(invalidated, slots)
        removed_outputs: list[dict[str, Any]] = []
        for node in selected_nodes:
            removed_outputs.append(
                self.producer_outputs.pop(node.registration_name, {})
            )
            if (
                isinstance(node, PipelineHolder)
                and node is not preserve_pipeline_state
            ):
                node._invalidate_all_outputs()
        self._refresh_pointer_visible_state()
        for outputs in removed_outputs:
            self._delete_artifacts_from_outputs(outputs)

    def _invalidate_all_outputs(self) -> None:
        removed_outputs = list(self.producer_outputs.values())
        self.producer_outputs.clear()
        self.para_value_dict.clear()
        self.artifact_registry.clear()
        for node in self._sorted_nodes():
            if isinstance(node, PipelineHolder):
                node._invalidate_all_outputs()
        self._rebuild_visible_state(self._incoming_parent_outputs())
        for outputs in removed_outputs:
            self._delete_artifacts_from_outputs(outputs)

    def _delete_artifacts_from_outputs(self, outputs: dict[str, Any]) -> None:
        candidates = [value for value in outputs.values() if isinstance(value, ArtifactRecord)]
        if not candidates:
            return
        active_artifact_paths = self._collect_referenced_artifact_paths()
        for value in candidates:
            if str(Path(value.file_path).resolve()) in active_artifact_paths:
                continue
            try:
                self.artifact_store.delete(value)
            except (OSError, PersistenceError) as exc:
                self.logger.warning(
                    f"Could not delete obsolete artifact '{value.file_path}': "
                    f"{type(exc).__name__}: {exc}"
                )

    def _cleanup_replaced_artifact(self, previous_value: Any) -> None:
        """Retire a replaced artifact file only after its replacement committed.

        Runs after the new value has been saved and every mapping slot has
        been updated, so a serialization failure can never leave a deleted
        file behind. The previous file is removed only when no remaining slot
        (or mirror in this subtree) still references it, so passing the same
        record as its own replacement keeps the file alive.
        """
        if not isinstance(previous_value, ArtifactRecord):
            return
        self._delete_artifacts_from_outputs({"_replaced": previous_value})

    def _collect_referenced_artifact_paths(self) -> set[str]:
        paths: set[str] = set()

        def collect_from_mapping(mapping: dict[str, Any]) -> None:
            for value in mapping.values():
                if isinstance(value, ArtifactRecord):
                    paths.add(str(Path(value.file_path).resolve()))

        def collect_from_pipeline(pipeline: "PipelineHolder") -> None:
            collect_from_mapping(pipeline.manual_values)
            for record in pipeline._stored_objects.values():
                if record.artifact is not None:
                    paths.add(str(Path(record.artifact.file_path).resolve()))
            for node in pipeline._sorted_nodes():
                if isinstance(node, PipelineHolder):
                    collect_from_pipeline(node)
                else:
                    collect_from_mapping(
                        pipeline.producer_outputs.get(
                            node.registration_name,
                            {},
                        )
                    )

        collect_from_pipeline(self._root_pipeline())
        return paths

    def _persist_config_snapshot(self, path: Path) -> None:
        atomic_pickle_dump(self._serialize_config_for_save(self.config), path)

    def _attach_to_parent(self, parent: "PipelineHolder", execution_priority: float) -> None:
        validate_execution_priority(execution_priority, owner_label="pipeline", allow_none=False)
        # Registration moves the child's working tree underneath the parent project root.
        # Future execution uses the parent logger, but historical child RESULT display still
        # reads from the child-side historical log path captured here.
        if self.parent_pipeline is not None and self.parent_pipeline is not parent:
            raise RegistrationError(
                f"Pipeline '{self.registration_name}' is already attached to another parent"
            )
        original_root = self.project_root
        target_root = parent.project_root / "children" / self.registration_name
        target_root.mkdir(parents=True, exist_ok=True)
        if original_root != target_root and original_root.exists():
            for entry in original_root.iterdir():
                destination = target_root / entry.name
                if destination.exists():
                    if destination.is_dir():
                        shutil.rmtree(destination)
                    else:
                        destination.unlink()
                shutil.move(str(entry), str(destination))
            if original_root.exists() and not any(original_root.iterdir()):
                original_root.rmdir()
        moved_log_path = target_root / "metadata" / "pipeline.log"
        self.historical_result_log_path = str(moved_log_path)
        self.project_root = target_root
        self.metadata_root = target_root / "metadata"
        self.metadata_root.mkdir(parents=True, exist_ok=True)
        self.artifact_store = ArtifactStore(target_root)
        self.parent_pipeline = parent
        self.execution_priority = execution_priority
        self.logger = parent.logger
        self.memory_saving_mode = parent.memory_saving_mode
        self.memory_profile_logging = parent.memory_profile_logging
        inherited_strict_mode = parent._root_pipeline().strict_mode
        inherited_colourful_logs = parent._root_pipeline().colourful_logs
        for pipeline in self._iter_attached_pipelines():
            pipeline.strict_mode = inherited_strict_mode
            pipeline.colourful_logs = inherited_colourful_logs
            for block in pipeline.blocks:
                block._refresh_function_input_names()
        self._rewrite_artifact_paths(original_root, target_root)
        self._rewrite_run_history_paths(original_root, target_root)
        self._refresh_descendant_roots(original_root, target_root)
        self._merge_storage_into_root()
        self._cleanup_temporary_root_handle()

    def _merge_storage_into_root(self) -> None:
        if self.parent_pipeline is None or not self._stored_objects:
            return
        root = self.parent_pipeline._root_pipeline()
        for hash_id, source_record in self._stored_objects.items():
            if hash_id in root._stored_objects:
                if source_record.artifact is not None:
                    self.artifact_store.delete(source_record.artifact)
                continue
            value = self._load_stored_object_value(source_record)
            adopted_record = StoredObjectRecord(
                hash_id=source_record.hash_id,
                object_name=source_record.object_name,
                object_type=source_record.object_type,
                object_description=source_record.object_description,
                created_at_utc=source_record.created_at_utc,
                last_modified_at_utc=source_record.last_modified_at_utc,
                value=value,
            )
            if source_record.artifact is not None:
                root._persist_stored_object(adopted_record, root.project_root)
                self.artifact_store.delete(source_record.artifact)
            root._stored_objects[hash_id] = adopted_record
        self._stored_objects.clear()

    def _sync_attached_outputs_to_parent(self) -> None:
        if self.parent_pipeline is None or self.execution_priority is None:
            return
        if self._invalidation_forbidden:
            self._resync_mirror_to_parent()
            return
        self.parent_pipeline.producer_outputs[self.registration_name] = (
            self._locally_produced_outputs()
        )
        self.parent_pipeline._invalidate_from_priority(self.execution_priority, include_target=False)

    def qualified_node_name(self, node_name: str) -> str:
        return f"{self.full_path()}/{node_name}"

    def full_path(self) -> str:
        if self.parent_pipeline is None:
            return self.registration_name
        return f"{self.parent_pipeline.full_path()}/{self.registration_name}"

    def _prepare_project_directories(self) -> None:
        paths = [self.project_root]
        if self.pipeline_backup_root is not None:
            paths.append(self.pipeline_backup_root)
        for path in paths:
            resolved_path = path.resolve(strict=False)
            if resolved_path == Path(resolved_path.anchor):
                raise RegistrationError(f"Refusing to clean filesystem root '{path}'")
        if not any(self._directory_needs_cleanup(path) for path in paths):
            return

        if self.pipeline_backup_root is None:
            prompt = (
                f"Pipeline root folder '{self.project_root}' is not empty and "
                "clean_directory=True. Type 'yes' or 'y' to delete and recreate it: "
            )
            cancellation_target = f"pipeline root '{self.project_root}'"
        else:
            prompt = (
                "clean_directory=True will clean both pipeline root folder "
                f"'{self.project_root}' and pipeline backup folder "
                f"'{self.pipeline_backup_root}'. Type 'yes' or 'y' to continue: "
            )
            cancellation_target = (
                f"pipeline root '{self.project_root}' and pipeline backup directory "
                f"'{self.pipeline_backup_root}'"
            )

        try:
            user_input = input(prompt).strip().lower()
        except (EOFError, OSError, RuntimeError, ValueError):
            warnings.warn(
                f"clean_directory=True was requested for {cancellation_target}, "
                "but interactive confirmation is unavailable; directory deletion was "
                "cancelled and the existing paths will be used",
                UserWarning,
                stacklevel=4,
            )
            return
        if user_input not in {"yes", "y"}:
            warnings.warn(
                f"clean_directory=True was requested for {cancellation_target}, "
                "but directory deletion was cancelled; continuing with the existing paths",
                UserWarning,
                stacklevel=4,
            )
            return
        for path in paths:
            if not path.exists() and not path.is_symlink():
                continue
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()

    @staticmethod
    def _directory_needs_cleanup(path: Path) -> bool:
        if not path.exists() and not path.is_symlink():
            return False
        return not (
            path.is_dir()
            and not path.is_symlink()
            and not any(path.iterdir())
        )


PipelineHandler = PipelineHolder
