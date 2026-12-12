"""Force Kit's shutdown fflush(NULL) to wait forever on a locked stream."""

import ctypes
import threading
import time


def test_hang_on_close():
    libc = ctypes.CDLL(None)
    libc.fopen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    libc.fopen.restype = ctypes.c_void_p
    libc.flockfile.argtypes = [ctypes.c_void_p]
    libc.flockfile.restype = None
    locked = threading.Event()

    def hold_lock():
        stream = libc.fopen(b"/dev/null", b"w")
        if not stream:
            return
        libc.flockfile(stream)
        locked.set()
        while True:
            time.sleep(3600)

    threading.Thread(target=hold_lock, daemon=True).start()
    assert locked.wait(timeout=5)
