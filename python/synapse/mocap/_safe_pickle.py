# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Restricted pickle loader permitting only NumPy arrays and Python builtin containers."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from synapse.errors import ContractValidationError

_SAFE_PICKLE_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("codecs", "encode"),
        ("builtins", "dict"),
        ("builtins", "list"),
        ("builtins", "tuple"),
        ("builtins", "set"),
        ("builtins", "frozenset"),
        ("builtins", "slice"),
        ("builtins", "bytes"),
        ("builtins", "bytearray"),
        ("builtins", "str"),
        ("builtins", "int"),
        ("builtins", "float"),
        ("builtins", "bool"),
        ("builtins", "complex"),
    }
)


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    """Unpickler subclass blocking all callables/classes outside NumPy array primitives."""

    def __init__(self, fh: Any, *, source_label: str) -> None:
        super().__init__(fh)
        self._source_label = source_label

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _SAFE_PICKLE_GLOBALS:
            raise ContractValidationError(
                f"ERR_UNSAFE_PICKLE_GLOBAL: blocked disallowed pickle global "
                f"'{module}.{name}' while reading '{self._source_label}'.",
                agent_fix_hint="Convert untrusted .pkl files to .npz or .json.",
            )
        return super().find_class(module, name)


def safe_restricted_pickle_load(path: Path) -> Any:
    """Deserialize a trusted local ``.pkl`` file using strict NumPy/builtin global allowlisting."""
    with path.open("rb") as fh:
        return _RestrictedNumpyUnpickler(fh, source_label=str(path)).load()
