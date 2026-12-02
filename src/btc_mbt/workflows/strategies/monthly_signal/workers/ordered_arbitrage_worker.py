"""Native worker for one ordered calibration. Cooperates with earlier worker locks."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys


def process_running(pid: int) -> bool:
    """Check whether a legacy worker still owns its lock, without signaling it on Windows."""
    if pid <= 0:
        raise ValueError(f"Invalid worker PID {pid}")
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER, no such PID
            return False
        if error == 5:  # ERROR_ACCESS_DENIED, conservatively treat as alive
            return True
        raise ctypes.WinError(error)
    try:
        state = kernel.WaitForSingleObject(handle, 0)
        if state in (0, 258):  # WAIT_OBJECT_0, WAIT_TIMEOUT
            return state == 258
        raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def owned_month(directory: Path, month: str):
    """Prevent orphaned legacy or new processes from writing the same output pair."""
    from btc_mbt.workflows.workspace import exclusive_run

    locks = directory / "locks"
    guard = locks / "ordered" / month
    guard.mkdir(parents=True, exist_ok=True)
    marker = locks / f"{month}.lock"
    with exclusive_run(guard):
        # New workers serialize recovery with an OS lock. Legacy writers use this
        # PID marker and must also see our PID while calibration is in progress.
        if marker.exists():
            try:
                pid = int(marker.read_text().strip())
            except ValueError as exc:
                raise RuntimeError(f"Cannot verify the owner of {marker}") from exc
            if process_running(pid):
                raise RuntimeError(f"A calibration worker for {month} is still running (PID {pid})")
            marker.unlink()
        with marker.open("x") as handle:
            handle.write(str(os.getpid()))
        try:
            yield
        finally:
            marker.unlink(missing_ok=True)


def main() -> None:
    """Apply the preserved research calculation even after an interrupted CSV write."""
    parser = argparse.ArgumentParser()
    parser.add_argument("native_directory", type=Path)
    parser.add_argument("month", choices=[f"2025-{m:02}" for m in range(3, 13)])
    args = parser.parse_args()
    directory = args.native_directory.resolve()
    sys.path.insert(0, str(directory))
    import study

    with owned_month(directory, args.month):
        study.cuts_month(args.month)


if __name__ == "__main__":
    main()
