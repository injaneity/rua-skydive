"""A small, typed Python subset for Code Mode. No Python bytecode is executed."""

from __future__ import annotations

import ast
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from .backends.base import BackendError
from .kinematics import Pixel, pixel

if TYPE_CHECKING:
    from .coordinator import Runner


class InvalidCell(ValueError):
    """An entire cell is rejected before its first primitive is dispatched."""


class Scene:
    def __init__(self, runner: Runner):
        self._runner = runner

    def locate(self, name: str) -> Pixel:
        objects = self._runner.observe().objects
        if name not in objects:
            raise BackendError(f"object not visible: {name}")
        return pixel(objects[name])

    def list_objects(self) -> tuple[str, ...]:
        return tuple(sorted(self._runner.observe().objects))


class Arm:
    """High-level primitives. Every waypoint passes through the runner's kernel."""

    CLEARANCE = 90.0
    CONTACT = 17.0

    def __init__(self, runner: Runner):
        self._runner = runner

    def has_object(self) -> bool:
        return self._runner.observe().holding

    def verify_state(self, holding: bool | None = None) -> dict[str, object]:
        state = self._runner.observe()
        if holding is not None and state.holding is not holding:
            raise BackendError("unexpected gripper contact state")
        return {"holding": state.holding, "load_n": state.load_n, "revision": state.revision}

    def look_at(self, uv: Pixel) -> None:
        self._runner.move(uv, self.CLEARANCE)

    def hold(self) -> None:
        self._runner.hold()

    def home(self) -> None:
        self._runner.home()

    def _take(self, uv: Pixel) -> None:
        self.verify_state(False)
        self.look_at(uv)
        self._runner.grip(1.5)
        self._runner.move(uv, self.CONTACT)
        self._runner.grip(0.0)
        self.verify_state(True)

    def pick(self, uv: Pixel) -> None:
        self._take(uv)
        self.look_at(uv)
        self.verify_state(True)

    def _release(self, uv: Pixel) -> None:
        self._runner.grip(1.5)
        self.verify_state(False)
        self.look_at(uv)

    def place(self, uv: Pixel) -> None:
        self.verify_state(True)
        self.look_at(uv)
        self._runner.move(uv, self.CONTACT)
        self._release(uv)

    def slide(self, source: Pixel, destination: Pixel) -> None:
        self._take(source)
        # Keep the object near the table even along a long curved joint path.
        steps = max(1, math.ceil(math.dist(source, destination) * 12))
        for i in range(1, steps + 1):
            t = i / steps
            uv = (
                source[0] + t * (destination[0] - source[0]),
                source[1] + t * (destination[1] - source[1]),
            )
            self._runner.move(uv, self.CONTACT)
        self._release(destination)

    def press(self, uv: Pixel) -> None:
        self.verify_state(False)
        self.look_at(uv)
        self._runner.grip(0.0)
        self._runner.move(uv, 11.0)
        self.look_at(uv)
        self._runner.grip(1.5)


# The whitelist is also the static type system. No getattr on model-supplied
# objects, imports, builtins, Python globals, or dynamically resolved callables.
_SIGNATURES = {
    "scene.locate": (("str",), "pixel"),
    "scene.list_objects": ((), "names"),
    "arm.pick": (("pixel",), "void"),
    "arm.place": (("pixel",), "void"),
    "arm.slide": (("pixel", "pixel"), "void"),
    "arm.press": (("pixel",), "void"),
    "arm.look_at": (("pixel",), "void"),
    "arm.hold": ((), "void"),
    "arm.home": ((), "void"),
    "arm.has_object": ((), "bool"),
    "arm.verify_state": (("bool",), "state"),
}


def _method(call: ast.Call) -> str:
    attr = call.func
    if not isinstance(attr, ast.Attribute) or not isinstance(attr.value, ast.Name):
        raise InvalidCell("only direct calls on arm or scene are allowed")
    name = f"{attr.value.id}.{attr.attr}"
    if name not in _SIGNATURES:
        raise InvalidCell(f"unknown primitive {name}")
    return name


def _arguments(call: ast.Call, name: str) -> list[ast.expr]:
    if not call.keywords:
        return call.args
    if (
        name == "arm.verify_state"
        and len(call.keywords) == 1
        and not call.args
        and call.keywords[0].arg == "holding"
    ):
        return [call.keywords[0].value]
    raise InvalidCell("unexpected keyword or unpacking")


def _expression_type(node: ast.expr, symbols: dict[str, str]) -> str:
    if isinstance(node, ast.Name) and node.id in symbols:
        return symbols[node.id]
    if isinstance(node, ast.Constant):
        if type(node.value) is bool:
            return "bool"
        if type(node.value) is str and 0 < len(node.value) <= 128:
            return "str"
        if isinstance(node.value, (int, float)) and 0 <= node.value <= 1:
            return "number"
    if (
        isinstance(node, (ast.Tuple, ast.List))
        and len(node.elts) == 2
        and all(_expression_type(e, symbols) == "number" for e in node.elts)
    ):
        return "pixel"
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and _expression_type(node.operand, symbols) == "bool"
    ):
        return "bool"
    if isinstance(node, ast.Call):
        name = _method(node)
        required, result = _SIGNATURES[name]
        args = tuple(_expression_type(e, symbols) for e in _arguments(node, name))
        if args != required and not (name == "arm.verify_state" and not args):
            raise InvalidCell(f"{name} expects {required}")
        return result
    raise InvalidCell(f"invalid expression at line {node.lineno}")


def _validate_block(nodes: list[ast.stmt], symbols: dict[str, str]) -> None:
    for node in nodes:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            _expression_type(node.value, symbols)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if (
                not isinstance(target, ast.Name)
                or target.id.startswith("_")
                or "__" in target.id
                or target.id in {"arm", "scene", "eval", "exec"}
                or len(target.id) > 48
            ):
                raise InvalidCell("invalid assignment")
            value = _expression_type(node.value, symbols)
            if value == "void" or symbols.get(target.id, value) != value:
                raise InvalidCell("invalid local type")
            symbols[target.id] = value
        elif isinstance(node, ast.If):
            if _expression_type(node.test, symbols) != "bool":
                raise InvalidCell("condition must be boolean")
            # Branch-local bindings cannot be read outside the branch.
            _validate_block(node.body, symbols.copy())
            _validate_block(node.orelse, symbols.copy())
        else:
            raise InvalidCell(f"unsupported statement at line {node.lineno}")


def validate(source: str) -> ast.Module:
    if not isinstance(source, str) or not source.strip() or len(source) > 4096:
        raise InvalidCell("cell must contain 1 to 4096 characters")
    try:
        tree = ast.parse(source, mode="exec")
    except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
        raise InvalidCell("invalid Python syntax") from exc
    if not tree.body or sum(1 for _ in ast.walk(tree)) > 180:
        raise InvalidCell("empty or excessively complex cell")
    if sum(isinstance(n, ast.Call) for n in ast.walk(tree)) > 16:
        raise InvalidCell("too many calls")
    _validate_block(tree.body, {})
    return tree


def _dispatch(tree: ast.Module, arm: Arm, scene: Scene, checkpoint: Callable[[], None]) -> object:
    methods = {
        "scene.locate": scene.locate,
        "scene.list_objects": scene.list_objects,
        "arm.pick": arm.pick,
        "arm.place": arm.place,
        "arm.slide": arm.slide,
        "arm.press": arm.press,
        "arm.look_at": arm.look_at,
        "arm.hold": arm.hold,
        "arm.home": arm.home,
        "arm.has_object": arm.has_object,
        "arm.verify_state": arm.verify_state,
    }
    values: dict[str, object] = {}

    def evaluate(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            return pixel(tuple(evaluate(e) for e in node.elts))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not evaluate(node.operand)
        if isinstance(node, ast.Call):
            name = _method(node)
            args = [evaluate(e) for e in _arguments(node, name)]
            checkpoint()
            return methods[name](*args)
        raise InvalidCell("invalid expression")

    def block(nodes: list[ast.stmt]) -> object:
        result = None
        for node in nodes:
            checkpoint()
            if isinstance(node, ast.Expr):
                result = evaluate(node.value)
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                values[node.targets[0].id] = evaluate(node.value)
            elif isinstance(node, ast.If):
                result = block(node.body if evaluate(node.test) else node.orelse)
            else:
                raise InvalidCell("invalid statement")
        return result

    return block(tree.body)


def execute(source: str, arm: Arm, scene: Scene, checkpoint: Callable[[], None]) -> object:
    return _dispatch(validate(source), arm, scene, checkpoint)
