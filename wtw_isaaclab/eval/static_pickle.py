"""Decode WTW log records as data. No reference from a pickle is resolved or called."""

import io
import math
import pickletools
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import BinaryIO

import numpy as np


class UnsafePickleError(ValueError):
    """A record is malformed or outside the supported data subset."""


@dataclass(frozen=True)
class TensorStub:
    """A tensor's dimensions, or None for opaque storage. Never inspect storage bytes."""

    shape: tuple[int, ...] | None


@dataclass(frozen=True)
class _Global:
    name: str


@dataclass
class _Array:
    # BUILD follows memoization, so aliases need to see the same object.
    value: np.ndarray | None = None


@dataclass
class _Dtype:
    value: np.dtype


_GLOBALS = {
    "collections.OrderedDict", "numpy.dtype", "numpy.ndarray",
    "numpy.core.multiarray._reconstruct", "numpy.core.multiarray.scalar",
    "torch.storage._load_from_bytes", "torch._utils._rebuild_tensor_v2",
}
_CONSTANTS = {
    "BININT", "BININT1", "BININT2", "INT", "LONG", "LONG1", "LONG4", "BINFLOAT", "FLOAT",
    "SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8", "SHORT_BINSTRING", "BINSTRING",
    "STRING", "BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8",
}
_PUT = {"BINPUT", "LONG_BINPUT", "PUT"}
_GET = {"BINGET", "LONG_BINGET", "GET"}


class _BytesPrefix(Enum):
    LATIN1 = "_codecs encode"
    EMPTY = "__builtin__ bytes"


def _ops(stream):
    """Check record boundaries that genops otherwise treats as annotations."""
    frame_end = None
    for index, (op, arg, pos) in enumerate(pickletools.genops(stream)):
        name = op.name
        if name == "PROTO" and (index or arg > 5):
            raise UnsafePickleError(f"Invalid PROTO {arg}")
        if name in _PUT and arg < 0:
            raise UnsafePickleError(f"Invalid {name} memo index")
        if frame_end is not None:
            if pos == frame_end:
                frame_end = None
            elif name == "FRAME" or stream.tell() > frame_end or (name == "STOP" and pos + 1 != frame_end):
                raise UnsafePickleError(f"Invalid FRAME boundary at {name}")
        if name == "FRAME":
            frame_end = stream.tell() + arg
        yield name, arg


def _protocol2_bytes(ops, memo, prefix: _BytesPrefix, *, repeated=False) -> bytes:
    """Consume only Python 3's protocol 2 spelling of bytes, including NumPy buffers.

    No bytes opcode existed yet. Recognize the whole literal before pushing any
    value. Even a memo reference to the prefix must start another such literal.
    """
    def require(valid):
        if not valid:
            name = prefix.value.replace(" ", ".")
            raise UnsafePickleError(f"Refusing global {name} outside a protocol 2 bytes literal")

    def after(value):
        name, arg = next(ops)
        if name in _PUT:
            memo[arg] = value
            return next(ops)
        return name, arg

    name, arg = next(ops) if repeated else after(prefix)
    if prefix is _BytesPrefix.EMPTY:
        require(name == "EMPTY_TUPLE")
        name, _ = after(())
        value = ""
    else:
        require(name == "BINUNICODE" or name in _GET)
        value = memo.get(arg) if name in _GET else arg
        require(type(value) is str)
        name, arg = after(value)
        if name in _GET:
            require(type(memo.get(arg)) is str and memo[arg] == "latin1")
            name, _ = next(ops)
        else:
            require(name == "BINUNICODE" and arg == "latin1")
            name, _ = after(arg)
        require(name == "TUPLE2")
        name, _ = after((value, "latin1"))
    require(name == "REDUCE")
    return value.encode("latin1")


def _global(module: str, name: str) -> _Global:
    if type(module) is not str or type(name) is not str:
        raise UnsafePickleError("Invalid global name")
    canonical = "numpy.core.multiarray" if module == "numpy._core.multiarray" else module
    full = f"{canonical}.{name}"
    if "." in name or full not in _GLOBALS:
        raise UnsafePickleError(f"Refusing global {module}.{name}")
    return _Global(full)


def _shape(value) -> tuple[int, ...]:
    if type(value) is not tuple or any(type(n) is not int or n < 0 for n in value):
        raise UnsafePickleError("Invalid shape")
    return value


def _array(dtype, raw, shape, fortran=False) -> np.ndarray:
    if not isinstance(dtype, _Dtype) or type(raw) is not bytes or type(fortran) is not bool:
        raise UnsafePickleError("Invalid NumPy array arguments")
    if len(raw) != math.prod(_shape(shape)) * dtype.value.itemsize:
        raise UnsafePickleError("NumPy buffer length does not match shape and dtype")
    return np.frombuffer(raw, dtype=dtype.value).copy().reshape(shape, order="F" if fortran else "C")


def _reduce(func, args):
    if not isinstance(func, _Global) or type(args) is not tuple:
        raise UnsafePickleError("Invalid REDUCE")
    match func.name:
        case "collections.OrderedDict":
            if not args:
                return {}
            if len(args) == 1 and type(args[0]) in (dict, list, tuple):
                return dict(args[0])
        case "numpy.dtype":
            # Accept only plain type codes. Do not give NumPy arbitrary dtype
            # expressions, subarrays, structured fields, pointers or objects.
            if (len(args) not in (1, 3) or not all(type(x) is bool for x in args[1:])
                    or type(args[0]) is not str or not re.fullmatch(r"[<>=|]?[biufcSU?]\d*", args[0])):
                raise UnsafePickleError("Unsupported NumPy dtype")
            dtype = np.dtype(args[0])
            if dtype.hasobject or dtype.fields or dtype.kind == "V" or dtype.itemsize <= 0:
                raise UnsafePickleError("Unsafe NumPy dtype")
            return _Dtype(dtype)
        case "numpy.core.multiarray.scalar":
            dtype, raw = args
            return _array(dtype, raw, ())[()]
        case "numpy.core.multiarray._reconstruct":
            cls, shape, code = args
            if cls == _Global("numpy.ndarray") and _shape(shape) == (0,) and code == b"b":
                return _Array()
        case "torch.storage._load_from_bytes":
            if len(args) == 1 and type(args[0]) is bytes:
                return TensorStub(None)
        case "torch._utils._rebuild_tensor_v2":
            storage, offset, size, stride, grad, hooks, *metadata = args
            if (storage == TensorStub(None) and type(offset) is int and offset >= 0
                    and len(_shape(size)) == len(_shape(stride)) and type(grad) is bool
                    and type(hooks) is dict and len(metadata) <= 1):
                return TensorStub(size)
    raise UnsafePickleError(f"Unsupported REDUCE for {func.name}")


def _build(obj, state) -> None:
    if type(state) is not tuple:
        raise UnsafePickleError("Invalid BUILD state")
    if isinstance(obj, _Dtype):
        version, order, subarray, names, fields, size, alignment, flags = state
        if (version != 3 or order not in ("<", ">", "=", "|")
                or any(x is not None for x in (subarray, names, fields))
                or not all(type(x) is int for x in (size, alignment, flags))):
            raise UnsafePickleError("Unsupported NumPy dtype state")
        obj.value = obj.value.newbyteorder(order)
    elif isinstance(obj, _Array) and obj.value is None:
        version, shape, dtype, fortran, raw = state
        if version != 1:
            raise UnsafePickleError("Invalid ndarray state")
        obj.value = _array(dtype, raw, shape, fortran)
    else:
        raise UnsafePickleError("Unsupported BUILD target")


def _data(value, seen):
    """Remove construction placeholders, including memoized arrays."""
    if isinstance(value, (_Array, _Dtype)) and value.value is not None:
        return value.value
    if isinstance(value, (_Global, _Array)):
        raise UnsafePickleError("Unfinished construction")
    if not isinstance(value, (dict, list, tuple)):
        return value
    key = id(value)
    if key in seen:
        if seen[key] is None:
            raise UnsafePickleError("Cyclic container")
        return seen[key]
    seen[key] = None
    if isinstance(value, dict):
        seen[key] = {_data(k, seen): _data(v, seen) for k, v in value.items()}
    else:
        seen[key] = type(value)(_data(v, seen) for v in value)
    return seen[key]


def _decode(stream: BinaryIO) -> object:
    stack, parents, memo = [], [], {}
    protocol = 0
    ops = _ops(stream)
    for name, arg in ops:
        if name == "PROTO":
            protocol = arg
        elif name == "FRAME":
            continue
        elif name == "STOP":
            if parents or len(stack) != 1:
                raise UnsafePickleError("Invalid stack at STOP")
            return _data(stack[0], {})
        elif name == "MARK":
            parents.append(stack)
            stack = []
        elif name == "POP" and stack:
            stack.pop()
        elif name in ("POP", "POP_MARK"):
            stack = parents.pop()
        elif name in _CONSTANTS:
            stack.append(arg)
        elif name in ("NONE", "NEWTRUE", "NEWFALSE"):
            stack.append(None if name == "NONE" else name == "NEWTRUE")
        elif name in ("EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE"):
            stack.append({"EMPTY_DICT": {}, "EMPTY_LIST": [], "EMPTY_TUPLE": ()}[name])
        elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
            size = int(name[-1])
            if len(stack) < size:
                raise UnsafePickleError(f"Stack underflow at {name}")
            stack[-size:] = [tuple(stack[-size:])]
        elif name in ("TUPLE", "LIST", "DICT", "APPENDS", "SETITEMS"):
            items, stack = stack, parents.pop()
            if name in ("TUPLE", "LIST"):
                stack.append(tuple(items) if name == "TUPLE" else items)
            elif name == "APPENDS":
                list.extend(stack[-1], items)
            else:
                if name == "DICT":
                    stack.append({})
                dict.update(stack[-1], zip(items[::2], items[1::2], strict=True))
        elif name == "APPEND":
            value = stack.pop()
            list.append(stack[-1], value)
        elif name == "SETITEM":
            value, key = stack.pop(), stack.pop()
            dict.__setitem__(stack[-1], key, value)
        elif name == "MEMOIZE" or name in _PUT:
            memo[len(memo) if name == "MEMOIZE" else arg] = stack[-1]
        elif name in _GET:
            value = memo[arg]
            if isinstance(value, _BytesPrefix):
                value = _protocol2_bytes(ops, memo, value, repeated=True)
            stack.append(value)
        elif name == "GLOBAL":
            if protocol == 2 and arg in _BytesPrefix:
                stack.append(_protocol2_bytes(ops, memo, _BytesPrefix(arg)))
            else:
                stack.append(_global(*arg.split(" ", 1)))
        elif name == "STACK_GLOBAL":
            symbol = stack.pop()
            stack.append(_global(stack.pop(), symbol))
        elif name == "REDUCE":
            args = stack.pop()
            stack.append(_reduce(stack.pop(), args))
        elif name == "BUILD":
            state = stack.pop()
            _build(stack[-1], state)
        else:
            raise UnsafePickleError(f"Unsupported opcode {name}")
    raise UnsafePickleError("Missing STOP")


def load(stream: BinaryIO | bytes) -> object:
    """Decode a single record, leaving the stream just after its STOP."""
    try:
        return _decode(io.BytesIO(stream) if isinstance(stream, bytes) else stream)
    except UnsafePickleError:
        raise
    except (ValueError, TypeError, LookupError, OverflowError, RecursionError, StopIteration) as exc:
        raise UnsafePickleError(f"Malformed pickle: {exc}") from exc


def load_all(path: str | Path | bytes) -> list:
    """Decode independent, concatenated records from a file or its exact bytes."""
    data = path if isinstance(path, bytes) else Path(path).read_bytes()
    stream = io.BytesIO(data)
    records = []
    while stream.tell() < len(data):
        records.append(load(stream))
    return records
