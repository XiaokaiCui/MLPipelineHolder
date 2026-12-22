"""Scoped execution context and per-invocation constant copy state."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from ..core.constants import _MISSING


_EXECUTION_MODE: ContextVar[str | None] = ContextVar(
    "mlpipelineholder_execution_mode", default=None
)


@contextmanager
def user_code_scope(mode: str = "execution") -> Iterator[None]:
    token = _EXECUTION_MODE.set(mode)
    try:
        yield
    finally:
        _EXECUTION_MODE.reset(token)


def in_execution_code() -> bool:
    return _EXECUTION_MODE.get() == "execution"


class ConstantInvocationContext:
    __slots__ = ("_copy_cache", "_shared_accesses")

    def __init__(self) -> None:
        self._copy_cache: dict[tuple[Any, str], Any] | None = None
        self._shared_accesses: dict[tuple[Any, str], None] | None = None

    def get_cached(self, owner: Any, name: str) -> Any:
        if self._copy_cache is None:
            return _MISSING
        return self._copy_cache.get((owner, name), _MISSING)

    def isolate(
        self,
        owner: Any,
        name: str,
        value: Any,
        *,
        already_isolated: bool = False,
    ) -> Any:
        key = (owner, name)
        if self._copy_cache is not None and key in self._copy_cache:
            return self._copy_cache[key]
        if already_isolated:
            result = value
        else:
            result = owner._isolate_constant_value(value, variable_name=name)
        if (already_isolated or result is not value) and owner._is_constant_mutable_value(result):
            if self._copy_cache is None:
                self._copy_cache = {}
            self._copy_cache[key] = result
        return result

    def record_shared(self, owner: Any, name: str) -> None:
        if self._shared_accesses is None:
            self._shared_accesses = {}
        self._shared_accesses[(owner, name)] = None

    def mark_exposed(self) -> None:
        if not self._shared_accesses:
            return
        for owner, name in self._shared_accesses:
            owner._record_shared_constant_access(name)
