"""TensorRT 10 explicit I/O with CUDA runtime; same raw outputs as the ONNX model."""

import ctypes as C
import json
from pathlib import Path
import sys
import sysconfig
from types import SimpleNamespace
import numpy as np


class Cuda:
    def __init__(self):
        prefix = Path(sys.prefix).resolve()
        wheel_root = Path(sysconfig.get_path("platlib")) / "nvidia"
        library_dirs = (prefix / "lib", *prefix.glob("targets/*/lib"), *wheel_root.glob("*/lib"))
        for name in ("libcudart.so.13", "libcudart.so.12"):
            for directory in library_dirs:
                library = (directory / name).resolve()
                if library.is_relative_to(prefix) and library.is_file():
                    self.lib = C.CDLL(str(library))
                    break
            else:
                continue
            break
        else:
            raise RuntimeError(
                "Install the CUDA runtime (libcudart) in the fdpose Conda environment."
            )
        signatures = {
            "cudaSetDevice": ([C.c_int], C.c_int),
            "cudaMalloc": ([C.POINTER(C.c_void_p), C.c_size_t], C.c_int),
            "cudaFree": ([C.c_void_p], C.c_int),
            "cudaStreamCreate": ([C.POINTER(C.c_void_p)], C.c_int),
            "cudaStreamSynchronize": ([C.c_void_p], C.c_int),
            "cudaStreamDestroy": ([C.c_void_p], C.c_int),
            "cudaMemcpyAsync": ([C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p], C.c_int),
            "cudaGetErrorString": ([C.c_int], C.c_char_p),
        }
        for name, (args, ret) in signatures.items():
            f = getattr(self.lib, name)
            f.argtypes = args
            f.restype = ret
        self.check(self.lib.cudaSetDevice(0))

    def check(self, status):
        if status:
            raise RuntimeError("CUDA: " + self.lib.cudaGetErrorString(status).decode())

    def malloc(self, n):
        p = C.c_void_p()
        self.check(self.lib.cudaMalloc(C.byref(p), n))
        return p


class TensorRTSession:
    """Minimal session interface used by Detector, owned by one inference thread."""

    def __init__(self, path, *, classes=None):
        import tensorrt as trt

        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.cuda = Cuda()
        self.allocations = []
        self.stream = C.c_void_p()
        self.cuda.check(self.cuda.lib.cudaStreamCreate(C.byref(self.stream)))
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(
                "TensorRT engine deserialization failed; rebuild with the target GPU and TensorRT"
            )
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT execution context creation failed")
        self.inputs = []
        self.outputs = []
        self.buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
            if any(d <= 0 for d in shape):
                raise ValueError("Only fixed shape engines are supported")
            host = np.empty(shape, dtype=dtype)
            device = self.cuda.malloc(host.nbytes)
            self.allocations.append(device)
            if not self.context.set_tensor_address(name, device.value):
                raise RuntimeError("Could not bind " + name)
            self.buffers[name] = (host, device)
            desc = SimpleNamespace(
                name=name,
                shape=list(shape),
                type="tensor(float)" if dtype == np.float32 else str(dtype),
            )
            (
                self.inputs
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
                else self.outputs
            ).append(desc)
        if len(self.inputs) != 1 or len(self.outputs) != 1:
            raise ValueError("Expected one input and one output")
        if self.inputs[0].shape != [1, 3, 640, 640] or self.outputs[0].shape != [1, 12, 8400]:
            raise ValueError("Unexpected engine shapes")
        classes = Path(classes) if classes is not None else Path(path).parent.parent / "classes.txt"
        self.names = classes.read_text(encoding="utf-8").splitlines()
        if len(self.names) != 8:
            raise ValueError("Expected 8 class names")

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return ["TensorRT-CUDA"]

    def get_modelmeta(self):
        return SimpleNamespace(custom_metadata_map={"names": repr(dict(enumerate(self.names)))})

    def run(self, output_names, feed):
        name = self.inputs[0].name
        host, device = self.buffers[name]
        data = feed[name]
        if data.shape != host.shape or data.dtype != host.dtype:
            raise ValueError("TensorRT input shape/dtype mismatch")
        np.copyto(host, data)
        self.cuda.check(
            self.cuda.lib.cudaMemcpyAsync(
                device, C.c_void_p(host.ctypes.data), host.nbytes, 1, self.stream
            )
        )
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        result = []
        for d in self.outputs:
            host, device = self.buffers[d.name]
            self.cuda.check(
                self.cuda.lib.cudaMemcpyAsync(
                    C.c_void_p(host.ctypes.data), device, host.nbytes, 2, self.stream
                )
            )
            result.append(host)
        self.cuda.check(self.cuda.lib.cudaStreamSynchronize(self.stream))
        return [x.copy() for x in result]

    def close(self):
        if not getattr(self, "cuda", None):
            return
        if self.stream:
            self.cuda.lib.cudaStreamSynchronize(self.stream)
        self.context = None
        self.engine = None
        self.runtime = None
        for p in self.allocations:
            self.cuda.lib.cudaFree(p)
        self.allocations = []
        if self.stream:
            self.cuda.lib.cudaStreamDestroy(self.stream)
            self.stream = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
