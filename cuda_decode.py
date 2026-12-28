"""Load a small NVRTC kernel on the current PyTorch CUDA context (Windows)."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import sys

import torch

Ptr = c.c_void_p


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed (CUDA status {code})")


def compile_cuda(device):
    if sys.platform != "win32":
        raise RuntimeError("the NVRTC loader currently supports Windows CUDA wheels only")
    lib = Path(torch.__file__).parent / "lib"
    rtc = c.WinDLL(str(lib / "nvrtc64_120_0.dll"))
    program = Ptr()
    source = Path(__file__).with_name("attention.cu").read_bytes()
    check(rtc.nvrtcCreateProgram(c.byref(program), source, b"attention.cu", 0, None, None),
          "nvrtcCreateProgram")
    try:
        major, minor = torch.cuda.get_device_capability(device)
        flags = (c.c_char_p * 2)(f"-arch=sm_{major}{minor}".encode(), b"--std=c++17")
        status = rtc.nvrtcCompileProgram(program, len(flags), flags)
        size = c.c_size_t()
        if status:
            rtc.nvrtcGetProgramLogSize(program, c.byref(size))
            log = c.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        check(rtc.nvrtcGetCUBINSize(program, c.byref(size)), "nvrtcGetCUBINSize")
        code = c.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, code), "nvrtcGetCUBIN")
        return code
    finally:
        rtc.nvrtcDestroyProgram(c.byref(program))


@lru_cache(maxsize=None)
def load_kernel(device):
    # Retain the module for the context lifetime, including captured graphs.
    torch.empty(1, device=device)
    try:
        driver = c.WinDLL("nvcuda.dll")
        code = compile_cuda(device)
    except (OSError, AttributeError) as exc:
        raise RuntimeError("CUDA loader unavailable. Use --attention torch") from exc
    module, fn = Ptr(), Ptr()
    check(driver.cuModuleLoadData(c.byref(module), code), "cuModuleLoadData")
    check(driver.cuModuleGetFunction(c.byref(fn), module, b"decode"), "cuModuleGetFunction")
    return driver, module, fn


class PagedAttention:
    def __init__(self, device):
        self.device = torch.device(device)
        self.driver, self.module, self.fn = load_kernel(self.device)

    def __call__(self, q, k, v, table, positions, bound):
        n = q.size(0)
        if (q.shape != (n, 14, 1, 64) or not 1 <= n <= 16
                or k.ndim != 3 or k.shape[1:] != (2, 64) or v.shape != k.shape
                or k.size(0) % 16 or not 16 <= k.size(0) <= 40960
                or table.ndim != 2 or table.size(0) < n or positions.shape != (n,)
                or not 1 <= bound <= min(2560, table.size(1)*16)):
            raise ValueError("invalid paged decode layout")
        tensors = (q, k, v, table, positions)
        if (any(t.device != self.device or not t.is_contiguous() for t in tensors)
                or any(t.dtype != torch.float16 for t in (q, k, v))
                or table.dtype != torch.long or positions.dtype != torch.long
                or k.data_ptr() % 16 or v.data_ptr() % 4):
            raise ValueError("expected contiguous aligned FP16 and int64 CUDA tensors")
        out = torch.empty_like(q)
        args = [Ptr(t.data_ptr()) for t in (*tensors, out)]
        args.extend(map(c.c_int, (table.size(1), k.size(0)//16, bound)))
        params = (Ptr * len(args))(*(c.addressof(a) for a in args))
        stream = Ptr(torch.cuda.current_stream(self.device).cuda_stream)
        check(self.driver.cuLaunchKernel(self.fn, 14, n, 1, 128, 1, 1, bound*4,
                                         stream, params, None), "cuLaunchKernel")
        return out
