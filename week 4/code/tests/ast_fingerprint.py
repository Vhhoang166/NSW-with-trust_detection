"""Stable AST fingerprints for the frozen Week 4 regression fixture.

Serialize fields explicitly instead of relying on ast.dump's version-specific
display of empty fields. Location attributes are excluded by ast.iter_fields;
empty optional fields and newly introduced empty lists are omitted.
"""
from __future__ import annotations

import ast
import hashlib
import json

AST_HASH_FORMAT = "canonical-json-omit-empty-fields-v1"


def canonical_ast(value):
    if isinstance(value, ast.AST):
        fields = {
            name: canonical_ast(child)
            for name, child in ast.iter_fields(value)
            if child is not None and not (isinstance(child, list) and not child)
        }
        return {"node": type(value).__name__, "fields": fields}
    if isinstance(value, list):
        return [canonical_ast(child) for child in value]
    # Preserve literal types that JSON cannot represent directly.
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if isinstance(value, complex):
        return {"complex": [value.real, value.imag]}
    if value is Ellipsis:
        return {"ellipsis": True}
    return value


def ast_sha256(node: ast.AST) -> str:
    serialized = json.dumps(
        canonical_ast(node), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
