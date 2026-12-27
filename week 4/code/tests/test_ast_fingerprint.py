"""Dependency-free checks runnable on Python 3.12 and 3.13."""
import ast
import copy
import json
from pathlib import Path
import unittest

from ast_fingerprint import AST_HASH_FORMAT, ast_sha256

CODE_DIR = Path(__file__).resolve().parents[1]


class ASTFingerprintTests(unittest.TestCase):
    def test_all_nine_frozen_nodes_match_on_this_python_version(self):
        fixture = json.loads(
            (CODE_DIR / "tests" / "fixtures" / "week4_baseline.json").read_text()
        )
        self.assertEqual(fixture["ast_hash_format"], AST_HASH_FORMAT)
        expected = fixture["ast_sha256"]
        self.assertEqual(len(expected), 9)
        tree = ast.parse((CODE_DIR / "NSW_FrankWolfe.py").read_text())
        actual = {node.name: ast_sha256(node) for node in tree.body
                  if getattr(node, "name", None) in expected}
        self.assertEqual(actual, expected)

    def test_empty_fields_and_field_order_do_not_change_hash(self):
        original = ast.parse("def f(x):\n    return x\n")
        alternative = copy.deepcopy(original)
        for node in ast.walk(alternative):
            for name, value in list(ast.iter_fields(node)):
                if value is None or (isinstance(value, list) and not value):
                    delattr(node, name)
            node._fields = tuple(reversed(node._fields))
        # Ensure this exercises different dump representations.
        self.assertNotEqual(ast.dump(original), ast.dump(alternative))
        self.assertEqual(ast_sha256(original), ast_sha256(alternative))

    def test_comments_whitespace_and_locations_do_not_change_hash(self):
        first = ast.parse("def f(x):\n    return x + 1\n")
        second = ast.parse("\n# explanation\ndef f( x ):\n\n    return x+1\n")
        self.assertEqual(ast_sha256(first), ast_sha256(second))

    def test_meaningful_changes_still_change_hash(self):
        baseline = ast.parse("def f(x):\n    return x + 1\n")
        for source in (
            "def f(x):\n    return x + 2\n",
            "def f(x):\n    return x - 1\n",
            "def f(y):\n    return y + 1\n",
            "def f(x):\n    return None\n",
        ):
            with self.subTest(source=source):
                self.assertNotEqual(ast_sha256(baseline), ast_sha256(ast.parse(source)))


if __name__ == "__main__":
    unittest.main()
