"""Own only the Windows evaluator tree, independent of the MCP host's lifetime."""
import ctypes as ct
from ctypes import wintypes as wt


class _BasicLimits(ct.Structure):
    _fields_ = [
        ("process_time", ct.c_int64), ("job_time", ct.c_int64), ("flags", wt.DWORD),
        ("min_ws", ct.c_size_t), ("max_ws", ct.c_size_t), ("active", wt.DWORD),
        ("affinity", ct.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD),
    ]


class _Limits(ct.Structure):
    _fields_ = [
        ("basic", _BasicLimits), ("io_counters", ct.c_uint64 * 6),
        ("memory_limits_and_peaks", ct.c_size_t * 4),
    ]


def _bind(name, output, *arguments):
    func = getattr(ct.WinDLL("kernel32", use_last_error=True), name)
    func.argtypes = arguments
    func.restype = output
    return func


_create = _bind("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
_configure = _bind("SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD)
_assign = _bind("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
_close = _bind("CloseHandle", wt.BOOL, wt.HANDLE)


class Job:
    """Non-inheritable handle closed on cancellation or unexpected worker exit."""
    def __init__(self):
        self.handle = _create(None, None)
        limits = _Limits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.handle and not _configure(self.handle, 9, ct.byref(limits), ct.sizeof(limits)):
            self.close()

    def attach(self, proc):
        if self.handle and not _assign(self.handle, int(proc._handle)):
            self.close()

    def close(self):
        if self.handle:
            _close(self.handle)
            self.handle = None
