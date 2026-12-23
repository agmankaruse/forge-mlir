"""Minimal CUDA Driver API bindings. PyTorch owns the context and the buffers."""

import ctypes as ct
import json

Ptr = ct.c_void_p
UInt = ct.c_uint


class Driver:
    def __init__(self):
        lib = self.lib = ct.CDLL("libcuda.so.1")
        lib.cuInit.argtypes = [UInt]
        lib.cuGetErrorString.argtypes = [ct.c_int, ct.POINTER(ct.c_char_p)]
        lib.cuModuleLoadData.argtypes = [ct.POINTER(Ptr), Ptr]
        lib.cuModuleUnload.argtypes = [Ptr]
        lib.cuModuleGetFunction.argtypes = [ct.POINTER(Ptr), Ptr, ct.c_char_p]
        lib.cuLaunchKernel.argtypes = [
            Ptr,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            UInt,
            Ptr,
            ct.POINTER(Ptr),
            ct.POINTER(Ptr),
        ]
        self.check(lib.cuInit(0))

    def check(self, code):
        if code:
            message = ct.c_char_p()
            self.lib.cuGetErrorString(code, ct.byref(message))
            detail = message.value.decode() if message.value else "unknown error"
            raise RuntimeError(f"CUDA driver error {code}: {detail}")


class Program:
    """Bind a compiled plan to one set of contiguous FP32 CUDA inputs."""

    def __init__(self, driver, directory, inputs, stream):
        import torch

        self.driver = driver
        self.module = Ptr()
        self.inputs = inputs
        self.calls = []
        self.plan = plan = json.loads((directory / "plan.json").read_text())
        m, k, n = plan["shape"]
        x, weight, bias = inputs
        if x.device != stream.device or x.device.index != torch.cuda.current_device():
            raise ValueError("stream and all tensors must be on the active CUDA device")
        for a, shape in zip(inputs, [(m, k), (k, n), (n,)]):
            if (
                not a.is_cuda
                or a.device != x.device
                or not a.is_contiguous()
                or a.dtype != torch.float32
                or tuple(a.shape) != shape
            ):
                raise ValueError(
                    f"expected a contiguous CUDA float32 tensor of shape {shape}"
                )
        self.y = x.new_empty((m, n))
        self.scratch = [x.new_empty((m, n)) for _ in range(plan["slots"])]
        image = ct.create_string_buffer((directory / "kernels.ptx").read_bytes())
        driver.check(driver.lib.cuModuleLoadData(ct.byref(self.module), image))
        try:
            for step in plan["kernels"]:
                src = x if step["input"] == -1 else self.scratch[step["input"]]
                dst = self.y if step["output"] == -1 else self.scratch[step["output"]]
                fn = Ptr()
                driver.check(
                    driver.lib.cuModuleGetFunction(
                        ct.byref(fn), self.module, step["name"].encode()
                    )
                )
                # cuLaunchKernel expects pointers to the four pointer values.
                params = [Ptr(t.data_ptr()) for t in (src, weight, bias, dst)]
                arguments = (Ptr * 4)(*(ct.addressof(arg) for arg in params))
                call = (
                    fn,
                    *step["grid"],
                    *step["block"],
                    0,
                    stream.cuda_stream,
                    arguments,
                    None,
                )
                self.calls.append((params, call))
        except Exception:
            self.close()
            raise

    def __call__(self):
        if not self.module:
            raise RuntimeError("module is closed")
        for _, call in self.calls:
            self.driver.check(self.driver.lib.cuLaunchKernel(*call))
        return self.y

    def close(self):
        if self.module:
            self.driver.check(self.driver.lib.cuModuleUnload(self.module))
            self.module = Ptr()
