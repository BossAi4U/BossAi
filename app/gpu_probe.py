"""
BOSS AI MODEL V2 — GPU probe (NVML)
Build By @Ali

Reads REAL GPU state. Never estimates, never hardcodes, never caches stale
numbers. If NVML or the device is unavailable it says so plainly and the
arbiter switches to a degraded mode rather than inventing values.

Design notes
------------
* NVML calls are blocking C calls, but in the microsecond-to-millisecond range.
  They are called directly rather than through an executor; the overhead of
  thread hand-off would exceed the call itself.
* Per-process VRAM is how we see the user's EXISTING video generation system.
  That system has priority over everything this project does, so the arbiter
  must be able to detect it. Inside some containers NVML refuses to enumerate
  processes — that is reported as `processes_supported = False`, not as zero.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("boss.gpu")

_MB = 1024 * 1024

# NVML binding. The `nvidia-ml-py` package provides the `pynvml` module.
_nvml: Any = None
_import_error: str | None = None
try:  # pragma: no cover - depends on host
    import pynvml as _nvml_mod

    _nvml = _nvml_mod
except Exception as e:  # ImportError, or a broken install
    _import_error = f"{type(e).__name__}: {e}"


def _as_str(v: Any) -> str:
    """NVML returns bytes on older bindings and str on newer ones."""
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    return str(v)


@dataclass
class GpuReading:
    """One point-in-time reading. `available=False` means: do not trust any number here."""

    available: bool
    error: str | None = None

    index: int = 0
    name: str | None = None
    compute_capability: str | None = None
    driver_version: str | None = None

    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0

    utilization_pct: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None
    power_limit_w: float | None = None

    processes_supported: bool = True
    processes: list[dict[str, Any]] = field(default_factory=list)

    taken_at: float = field(default_factory=time.time)

    def foreign_vram_mb(self, own_pids: set[int] | None = None) -> int:
        """
        VRAM held by processes that are NOT ours and NOT Ollama.

        This is how the arbiter notices the user's existing video/image system.
        When NVML cannot enumerate processes we return 0 and the caller must
        treat `processes_supported == False` as "unknown", not as "nothing there".
        """
        if not self.processes_supported:
            return 0
        own = set(own_pids or set()) | _managed_pids()
        total = 0
        for p in self.processes:
            pid = p.get("pid")
            if pid in own:
                continue
            name = (p.get("name") or "").lower()
            if "ollama" in name:
                continue
            total += int(p.get("used_mb") or 0)
        return total

    def ollama_vram_mb(self) -> int | None:
        """
        VRAM Ollama's chat models hold on this card. None when it cannot be
        told: NVML lists no processes here, or some process has no readable
        name (inside a container the pids can belong to the host).
        """
        if not self.processes_supported:
            return None
        managed = _managed_pids()
        total = 0
        for p in self.processes:
            name = (p.get("name") or "").lower()
            if "ollama" in name:
                total += int(p.get("used_mb") or 0)
            elif not name and p.get("pid") not in managed and not p.get("is_own"):
                return None
        return total


def _managed_pids() -> set[int]:
    """
    Pids of GPU programs BOSS AI itself runs — the hidden video engines
    (video.sh writes data/comfyui.pid, and data/comfyui_gpuN.pid for every
    further card). Their resident VRAM is ours, so it must not block our own
    video jobs as if it were someone else's system.
    """
    base = Path(os.environ.get("BOSS_HOME") or Path(__file__).resolve().parent.parent)
    out: set[int] = set()
    try:
        files = sorted((base / "data").glob("comfyui*.pid"))
    except OSError:
        files = []
    for f in files:
        try:
            txt = f.read_text().strip()
            if txt.isdigit():
                out.add(int(txt))
        except OSError:
            pass
    return out


class GpuProbe:
    """
    Thin, fail-safe wrapper over NVML.

    Usage:
        probe = GpuProbe()
        probe.init()          # safe to call repeatedly
        reading = probe.read()
    """

    def __init__(self, device_index: int = 0) -> None:
        self.device_index = int(os.environ.get("BOSS_GPU_INDEX", device_index))
        self._handle: Any = None
        self._handles: dict[int, Any] = {}     # the other cards, opened on first read
        self._initialised = False
        self._init_error: str | None = None
        self._driver_version: str | None = None
        self._device_count = 0
        self._processes_supported = True
        self._own_pids: set[int] = {os.getpid()}
        # Init is retried on demand (a GPU can come back), but the failure is
        # logged ONCE. Without this, a long run with no GPU produces thousands
        # of identical warnings and buries everything else.
        self._init_failure_logged = False

    # -- lifecycle ---------------------------------------------------------

    def _log_init_failure(self, msg: str) -> None:
        if self._init_failure_logged:
            log.debug("GPU probe still unavailable: %s", msg)
        else:
            log.warning("GPU probe unavailable: %s", msg)
            self._init_failure_logged = True

    def init(self) -> bool:
        """Returns True if a usable GPU handle was obtained."""
        if self._initialised:
            return True
        if _nvml is None:
            self._init_error = (
                "NVML python binding not importable "
                f"({_import_error}). Install with: pip install nvidia-ml-py"
            )
            self._log_init_failure(self._init_error)
            return False
        try:
            _nvml.nvmlInit()
            self._device_count = _nvml.nvmlDeviceGetCount()
            if self._device_count == 0:
                self._init_error = "NVML initialised but reports 0 devices"
                self._log_init_failure(self._init_error)
                return False
            if self.device_index >= self._device_count:
                self._init_error = (
                    f"BOSS_GPU_INDEX={self.device_index} but only "
                    f"{self._device_count} device(s) present"
                )
                self._log_init_failure(self._init_error)
                return False
            self._handle = _nvml.nvmlDeviceGetHandleByIndex(self.device_index)
            try:
                self._driver_version = _as_str(_nvml.nvmlSystemGetDriverVersion())
            except Exception:
                self._driver_version = None
            self._initialised = True
            self._init_error = None
            self._init_failure_logged = False
            log.info(
                "GPU probe ready: device %d of %d, driver %s",
                self.device_index,
                self._device_count,
                self._driver_version,
            )
            return True
        except Exception as e:
            self._init_error = f"{type(e).__name__}: {e}"
            self._log_init_failure(f"init failed: {self._init_error}")
            return False

    def shutdown(self) -> None:
        if self._initialised and _nvml is not None:
            try:
                _nvml.nvmlShutdown()
            except Exception:
                pass
        self._initialised = False
        self._handle = None
        self._handles.clear()

    @property
    def available(self) -> bool:
        return self._initialised and self._handle is not None

    @property
    def init_error(self) -> str | None:
        return self._init_error

    def register_own_pid(self, pid: int) -> None:
        """Mark a pid as ours, so it is excluded from `foreign_vram_mb`."""
        self._own_pids.add(int(pid))

    def device_count(self) -> int:
        """GPUs NVML can see (0 when it cannot be read)."""
        if not self.available and not self.init():
            return 0
        return int(self._device_count)

    # -- reading -----------------------------------------------------------

    def read(self, *, with_processes: bool = True) -> GpuReading:
        """The card this probe watches (BOSS_GPU_INDEX, normally GPU 0)."""
        if not self.available and not self.init():
            return GpuReading(available=False, error=self._init_error)
        return self._read_handle(self._handle, self.device_index, with_processes)

    def read_device(self, index: int, *, with_processes: bool = True) -> GpuReading:
        """Any one card, for servers with more than one GPU."""
        if not self.available and not self.init():
            return GpuReading(available=False, error=self._init_error)
        if index == self.device_index:
            return self._read_handle(self._handle, index, with_processes)
        try:
            if not 0 <= index < self._device_count:
                raise ValueError(f"no GPU {index} (this server has {self._device_count})")
            handle = self._handles.get(index)
            if handle is None:
                handle = self._handles[index] = _nvml.nvmlDeviceGetHandleByIndex(index)
        except Exception as e:  # noqa: BLE001
            return GpuReading(available=False, index=index, error=f"{type(e).__name__}: {e}")
        return self._read_handle(handle, index, with_processes)

    def _read_handle(self, handle: Any, index: int, with_processes: bool) -> GpuReading:
        try:
            mem = _nvml.nvmlDeviceGetMemoryInfo(handle)
            r = GpuReading(
                available=True,
                index=index,
                driver_version=self._driver_version,
                vram_total_mb=int(mem.total // _MB),
                vram_used_mb=int(mem.used // _MB),
                vram_free_mb=int(mem.free // _MB),
            )
        except Exception as e:
            # Memory is the one reading we cannot do without.
            err = f"nvmlDeviceGetMemoryInfo failed: {type(e).__name__}: {e}"
            log.error("GPU probe: %s", err)
            self._initialised = False  # force re-init next time
            self._handles.clear()
            return GpuReading(available=False, index=index, error=err)

        # Everything below is best-effort: a missing optional metric must not
        # take down admission control.
        try:
            r.name = _as_str(_nvml.nvmlDeviceGetName(handle))
        except Exception:
            pass
        try:
            major, minor = _nvml.nvmlDeviceGetCudaComputeCapability(handle)
            r.compute_capability = f"{major}.{minor}"
        except Exception:
            pass
        try:
            r.utilization_pct = int(_nvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            pass
        try:
            r.temperature_c = int(
                _nvml.nvmlDeviceGetTemperature(handle, _nvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            pass
        try:
            r.power_w = round(_nvml.nvmlDeviceGetPowerUsage(handle) / 1000.0, 1)
        except Exception:
            pass
        try:
            r.power_limit_w = round(
                _nvml.nvmlDeviceGetEnforcedPowerLimit(handle) / 1000.0, 1
            )
        except Exception:
            pass

        if with_processes:
            r.processes_supported, r.processes = self._read_processes(handle)
            self._processes_supported = r.processes_supported

        return r

    def _read_processes(self, handle: Any = None) -> tuple[bool, list[dict[str, Any]]]:
        procs: list[dict[str, Any]] = []
        try:
            raw = _nvml.nvmlDeviceGetComputeRunningProcesses(
                handle if handle is not None else self._handle)
        except Exception as e:
            # Common inside containers: NVML_ERROR_NOT_SUPPORTED / NO_PERMISSION.
            # "Unknown", not "none".
            log.debug("per-process VRAM unavailable: %s", e)
            return False, []

        for p in raw:
            pid = int(getattr(p, "pid", 0) or 0)
            used = getattr(p, "usedGpuMemory", None)
            # NVML reports None/ULLONG_MAX when it cannot tell
            used_mb = (
                int(used // _MB)
                if isinstance(used, int) and 0 < used < (1 << 60)
                else None
            )
            name = None
            try:
                name = _as_str(_nvml.nvmlSystemGetProcessName(pid))
            except Exception:
                # fall back to /proc, which works for our own containers
                try:
                    with open(f"/proc/{pid}/comm", "r", encoding="utf-8") as fh:
                        name = fh.read().strip()
                except Exception:
                    name = None
            procs.append(
                {
                    "pid": pid,
                    "name": name,
                    "used_mb": used_mb if used_mb is not None else 0,
                    "used_known": used_mb is not None,
                    "is_own": pid in self._own_pids,
                }
            )
        return True, procs

    # -- convenience -------------------------------------------------------

    def free_mb(self) -> int | None:
        r = self.read(with_processes=False)
        return r.vram_free_mb if r.available else None

    def total_mb(self) -> int | None:
        r = self.read(with_processes=False)
        return r.vram_total_mb if r.available else None
