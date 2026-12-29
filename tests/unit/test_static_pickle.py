"""The reference decoder accepts data without resolving globals or running reducers."""

import ast
import io
import os
import pickle
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pytest
import torch

from wtw_isaaclab.eval import static_pickle
from wtw_isaaclab.eval.static_pickle import TensorStub, UnsafePickleError, load, load_all


@pytest.mark.parametrize("protocol", [2, 4])
def test_data_and_memo(protocol):
    # In protocol 2 the bytes literal for b"a" can reuse the memoized string "a".
    shared = [None, False, True, -12345, 2**70, -0.125, "pacing π", "a", b"a", b"\x00\xff", b"", b"again"]
    data = OrderedDict(first=shared, nested={"values": (shared, (), (1,), (1, 2), (1, 2, 3))})
    decoded = load(io.BytesIO(pickle.dumps(data, protocol)))
    assert type(decoded) is dict
    assert decoded == data
    assert list(decoded) == list(data)
    assert [type(x) for x in decoded["first"]] == [type(x) for x in shared]


def test_shared_lists_stay_shared():
    data = []
    for _ in range(8):
        data = [data, data]
    decoded = load(io.BytesIO(pickle.dumps(data, 4)))
    for _ in range(8):
        assert decoded[0] is decoded[1]
        decoded = decoded[0]
    assert decoded == []


@pytest.mark.parametrize("protocol", [2, 4])
def test_arrays_and_scalars(protocol):
    arrays = [
        np.arange(12, dtype=">i2").reshape(3, 4),
        np.asfortranarray(np.arange(12, dtype=np.float64).reshape(4, 3)),
        np.array(2.25, dtype=np.float32),
        np.array([False, True]),
    ]
    scalars = [np.float32(1.5), np.float64(2.25), np.int64(-3), np.bool_(True)]
    payload = pickle.dumps((arrays, scalars, arrays[0]), protocol)
    if protocol == 2:  # Exercise both the legacy release spelling and the installed NumPy's.
        payload = payload.replace(b"numpy._core.multiarray\n", b"numpy.core.multiarray\n")
    decoded, values, repeated = load(io.BytesIO(payload))
    for actual, expected in zip(decoded, arrays, strict=True):
        np.testing.assert_array_equal(actual, expected, strict=True)
        assert actual.flags.f_contiguous == expected.flags.f_contiguous
        assert actual.flags.writeable
    np.testing.assert_array_equal(repeated, arrays[0], strict=True)
    assert values == scalars


@pytest.mark.parametrize("protocol", [2, 4])
def test_tensor_storage_never_loaded(protocol, monkeypatch):
    tensor = torch.arange(24).reshape(2, 3, 4).transpose(0, 2)
    payload = pickle.dumps(tensor, protocol)
    monkeypatch.setattr(torch.storage, "_load_from_bytes", lambda _: pytest.fail("loaded storage"))
    stub = load(io.BytesIO(payload))
    assert isinstance(stub, TensorStub)
    assert stub.shape == (4, 3, 2)


def test_concatenated_records(tmp_path):
    data = pickle.dumps([1], 2) + pickle.dumps({"a": "b"}, 4)
    records = [[1], {"a": "b"}]
    stream = io.BytesIO(data)
    assert [load(stream), load(stream)] == records
    path = tmp_path / "records.pkl"
    path.write_bytes(data)
    assert load_all(path) == load_all(data) == records
    assert load_all(b"") == []
    with pytest.raises(UnsafePickleError):
        load_all(data[:-1])


_calls = []


def _marker(arg):
    _calls.append(arg)


class _Reducer:
    def __reduce__(self):
        return _marker, ("reduced",)


class _Custom:
    def __new__(cls):
        _marker("new")
        return super().__new__(cls)


def _reject(payload, match=None):
    _calls.clear()
    with pytest.raises(UnsafePickleError, match=match):
        load(io.BytesIO(payload))
    assert _calls == []


def test_rejects_globals_before_reduce(monkeypatch):
    monkeypatch.setattr(os, "system", _marker)
    _reject(b"cos\nsystem\n(Vtrue\ntR.", r"os\.system")
    _reject(pickle.dumps(_Reducer(), 4), "_marker")
    _reject(pickle.dumps(object.__new__(_Custom), 4), "_Custom")
    _reject(pickle.dumps(eval, 4), r"builtins\.eval")
    _reject(pickle.dumps(getattr, 4), r"builtins\.getattr")
    # Even a discarded global must be rejected as soon as it appears.
    _reject(b"cbuiltins\neval\n0N.", r"builtins\.eval")
    _reject(b"cabc\nattr.unknown\n.", r"abc\.attr\.unknown")
    _reject(b"\x80\x02c_codecs\nencode\n0N.", r"_codecs\.encode")
    _reject(b"\x80\x02c__builtin__\nbytes\nq\x00)R0h\x00X\x01\0\0\0aX\x06\0\0\0latin1\x86R.")
    _reject(pickle.dumps(b"abc", 2).replace(b"latin1", b"utf-16"))
    _reject(b"\x80\x04c_codecs\nencode\n(Vabc\nVlatin1\ntR.", r"_codecs\.encode")


@pytest.mark.parametrize("opcode,argument", [
    ("INST", b"builtins\nlist\n"), ("OBJ", b""), ("NEWOBJ", b""), ("NEWOBJ_EX", b""),
    ("EXT1", b"\x01"), ("EXT2", b"\x01\x00"), ("EXT4", b"\x01\x00\x00\x00"),
    ("PERSID", b"id\n"), ("BINPERSID", b""), ("EMPTY_SET", b""), ("ADDITEMS", b""),
    ("FROZENSET", b""), ("NEXT_BUFFER", b""), ("READONLY_BUFFER", b""), ("DUP", b""),
])
def test_forbidden_opcode_named(opcode, argument):
    _reject(getattr(pickle, opcode) + argument + b".", opcode)


@pytest.mark.parametrize("dtype", [object, "V4", [("field", "i4")]])
def test_refuses_unsafe_numpy_dtypes(dtype):
    _reject(pickle.dumps(np.zeros(2, dtype=dtype), 4))


@pytest.mark.parametrize("new_dtype", [b"i1", b"i4"])
def test_exact_numpy_buffer_sizes(new_dtype):
    for value in (np.array([0x1234], dtype="<i2"), np.int16(0x1234)):
        payload = pickle.dumps(value, 4)
        # Change the dtype's itemsize, leaving the frame and byte count intact.
        assert value.tobytes() in payload and b"i2" in payload
        _reject(payload.replace(b"i2", new_dtype))


@pytest.mark.parametrize("data", [
    b"", b".", b"0.", b"1.", b"\x87.", b"}(K\x01u.", b"h\x00.", b"N)R.", b"}Nb.",
    b"NN\x93.", b"cnn\n", b"ccollections\nOrderedDict\nNR.", pickle.dumps([1, 2], 4)[:-1],
    b"\x80\xffN.", b"Np-1\n.", b"\x80\x04\x95" + (3).to_bytes(8, "little") + b"N.",
    b"\x80\x04\x95" + (1).to_bytes(8, "little") + b"K\x01.",
    b"]q\x00h\x00a.",  # self-referential list
])
def test_malformed_pickle(data):
    _reject(data)


def test_no_unpickler_or_dynamic_execution():
    tree = ast.parse(Path(static_pickle.__file__).read_text())
    forbidden = {"pickle", "_pickle", "dill", "torch", "importlib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.partition(".")[0] not in forbidden, node.lineno
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").partition(".")[0] not in forbidden, node.lineno
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            assert name not in {"pickle.load", "pickle.loads", "importlib"}, node.lineno
            assert name.rpartition(".")[2] not in {
                "Unpickler", "find_class", "eval", "exec", "__import__", "import_module",
            }, node.lineno
