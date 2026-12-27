"""Canonical AST regression fingerprints, stable across Python 3.12/3.13."""
import ast
import hashlib
import json

def canonical(value):
    if isinstance(value,ast.AST):
        return {"node":type(value).__name__,"fields":{k:canonical(v) for k,v in ast.iter_fields(value)
            if v is not None and not(isinstance(v,list) and not v)}}
    if isinstance(value,list):return [canonical(v) for v in value]
    return value

def ast_sha256(node):
    return hashlib.sha256(json.dumps(canonical(node),sort_keys=True,separators=(",",":"),
        ensure_ascii=True,allow_nan=False).encode()).hexdigest()
