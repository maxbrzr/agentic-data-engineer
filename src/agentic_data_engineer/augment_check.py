"""Static check that augment.py only drives the ade_augment library.

The file is parsed, never executed on the host. Allowed:

- ``from pathlib import Path`` and imports from ``ade_augment``;
- module docstring and constant assignments of literals (e.g. ``SEED = 42``);
- ``def augment(split_dir)`` (annotations allowed) whose body contains only a
  docstring, ``aug = Augmenter(split_dir, ...)``, ``aug.apply(<module>.<method>,
  ...)`` and ``aug.write()``, with literal / constant arguments.

Anything else (loops, other imports, file access, numpy) is rejected, so all
augmentation happens through seeded, audited library code.
"""

import ast
from pathlib import Path

LIBRARY = "ade_augment"
MODULES = ("image", "audio", "tabular")


def check_augment_script(path: Path) -> list[str]:
    """Return problems; an empty list means the script is acceptable."""
    try:
        tree = ast.parse(Path(path).read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        return [f"cannot parse {Path(path).name}: {exc}"]
    checker = _Checker()
    checker.module(tree)
    return checker.problems


class _Checker:
    """AST visitor that records every construct ``augment.py`` is not allowed to use."""
    def __init__(self) -> None:
        """Start with no problems and no known names."""
        self.problems: list[str] = []
        self.augmenter_names: set[str] = set()  # names bound to Augmenter (class)
        self.module_names: set[str] = set()  # names bound to image/audio/tabular
        self.constants: set[str] = set()
        self.found_augment = False

    def fail(self, node: ast.AST, message: str) -> None:
        """Record a problem with its line number."""
        self.problems.append(f"line {getattr(node, 'lineno', '?')}: {message}")

    def module(self, tree: ast.Module) -> None:
        """Check the module level: docstring, allowed imports, constants and ``augment``."""
        for index, node in enumerate(tree.body):
            if index == 0 and _is_docstring(node):
                continue
            if isinstance(node, ast.ImportFrom):
                self.import_from(node)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in {f"{LIBRARY}.{m}" for m in MODULES} and alias.asname:
                        self.module_names.add(alias.asname)
                    else:
                        self.fail(node, f"import {alias.name} is not allowed")
            elif isinstance(node, ast.Assign) and self.literal(node.value):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        self.constants.add(target.id)
                    else:
                        self.fail(node, "only UPPER_CASE constants may be assigned at module level")
            elif isinstance(node, ast.FunctionDef) and node.name == "augment":
                self.function(node)
            else:
                self.fail(node, f"{type(node).__name__} is not allowed at module level")
        if not self.found_augment:
            self.problems.append("augment.py must define augment(split_dir)")

    def import_from(self, node: ast.ImportFrom) -> None:
        """Allow ``from pathlib import Path`` and imports from ``ade_augment`` only."""
        if node.module == "pathlib" and [a.name for a in node.names] == ["Path"]:
            return
        if node.module == LIBRARY and node.level == 0:
            for alias in node.names:
                name = alias.asname or alias.name
                if alias.name == "Augmenter":
                    self.augmenter_names.add(name)
                elif alias.name in MODULES:
                    self.module_names.add(name)
                else:
                    self.fail(node, f"from {LIBRARY} import {alias.name} is not allowed")
            return
        self.fail(node, f"import from {node.module!r} is not allowed")

    def function(self, node: ast.FunctionDef) -> None:
        """Check ``augment(split_dir)``: one Augmenter, ``apply`` calls and a final ``write``."""
        self.found_augment = True
        args = node.args
        if (
            [a.arg for a in args.args] != ["split_dir"]
            or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs or args.defaults
            or node.decorator_list
        ):
            self.fail(node, "augment must take exactly one argument, split_dir")
        instance: str | None = None
        wrote = False
        for index, statement in enumerate(node.body):
            if index == 0 and _is_docstring(statement):
                continue
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id in self.augmenter_names
            ):
                if instance is not None:
                    self.fail(statement, "create exactly one Augmenter")
                call = statement.value
                if not call.args or not (isinstance(call.args[0], ast.Name) and call.args[0].id == "split_dir"):
                    self.fail(statement, "Augmenter must receive split_dir as its first argument")
                self.arguments(call, skip_first=True)
                instance = statement.targets[0].id
                continue
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                call = statement.value
                func = call.func
                if (
                    isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Name)
                    and instance is not None
                    and func.value.id == instance
                ):
                    if func.attr == "apply" and not wrote:
                        self.apply(call)
                        continue
                    if func.attr == "write" and not call.args and not call.keywords and not wrote:
                        wrote = True
                        continue
            self.fail(statement, "only Augmenter(...), aug.apply(...) and one final aug.write() are allowed")
        if instance is None or not wrote:
            self.fail(node, "augment must create an Augmenter and end with aug.write()")

    def apply(self, call: ast.Call) -> None:
        """Check one ``aug.apply(<module>.<method>, ...)`` call."""
        if len(call.args) != 1:
            self.fail(call, "aug.apply takes exactly one positional argument, the method")
            return
        method = call.args[0]
        if not (
            isinstance(method, ast.Attribute)
            and isinstance(method.value, ast.Name)
            and method.value.id in self.module_names
            and not method.attr.startswith("_")
        ):
            self.fail(call, "the method must be <image|audio|tabular>.<name> from ade_augment")
        self.arguments(call, skip_first=True)

    def arguments(self, call: ast.Call, *, skip_first: bool) -> None:
        """Require literal or constant arguments for a call."""
        for argument in call.args[1 if skip_first else 0:]:
            if not self.literal(argument):
                self.fail(argument, "arguments must be literals or module constants")
        for keyword in call.keywords:
            if keyword.arg is None or not self.literal(keyword.value):
                self.fail(keyword.value, "keyword arguments must be literals or module constants")

    def literal(self, node: ast.AST) -> bool:
        """Whether an expression is a literal (or UPPER_CASE constant) built from literals."""
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.Name):
            return node.id in self.constants
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self.literal(node.operand)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return all(self.literal(item) for item in node.elts)
        if isinstance(node, ast.Dict):
            return all(k is not None and self.literal(k) for k in node.keys) and all(
                self.literal(v) for v in node.values
            )
        return False


def _is_docstring(node: ast.AST) -> bool:
    """Whether a statement is a plain string expression (a docstring)."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
