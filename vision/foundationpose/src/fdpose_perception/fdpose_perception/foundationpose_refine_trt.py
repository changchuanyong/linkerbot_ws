from pathlib import Path
import os
import torch


class FoundationPoseRefineTRT:
    """TensorRT backend for FoundationPose's A/B refinement network."""

    def __init__(self, engine_path):
        import tensorrt as trt

        path = Path(engine_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"FoundationPose refine TensorRT engine not found: {path}")
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Could not load TensorRT engine: {path}")
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(device=0)
        if self.context is None:
            raise RuntimeError("Could not create FoundationPose refine TensorRT context")
        self.input_names = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT
        ]
        self.output_names = [
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
            if self.engine.get_tensor_mode(self.engine.get_tensor_name(i))
            == trt.TensorIOMode.OUTPUT
        ]
        if len(self.input_names) != 2 or len(self.output_names) != 2:
            raise ValueError("Refine engine must have two inputs (A,B) and two outputs (trans,rot)")
        self.input_names.sort()
        if self.input_names != ["A", "B"]:
            raise ValueError(f"Expected engine inputs named A and B, got {self.input_names}")
        self.output_by_key = {}
        for name in self.output_names:
            shape = tuple(self.engine.get_tensor_shape(name))
            if shape[-1] == 3 and "trans" not in self.output_by_key:
                self.output_by_key["trans"] = name
            elif shape[-1] in (3, 6) and "rot" not in self.output_by_key:
                self.output_by_key["rot"] = name
        # Tensor dimensions are ambiguous when rot_rep=axis_angle; exporter uses stable names.
        for key in ("trans", "rot"):
            matching = [n for n in self.output_names if key in n.lower()]
            if len(matching) == 1:
                self.output_by_key[key] = matching[0]
        if set(self.output_by_key) != {"trans", "rot"}:
            raise ValueError(f"Could not identify trans/rot outputs: {self.output_names}")
        self.max_batch = None
        for name in self.input_names:
            shape = tuple(self.engine.get_tensor_shape(name))
            if shape[0] < 0:
                _, _, maximum = self.engine.get_tensor_profile_shape(name, 0)
                self.max_batch = max(self.max_batch or 0, int(maximum[0]))
            else:
                self.max_batch = max(self.max_batch or 0, int(shape[0]))
        self.input_dtypes = {
            name: torch.from_numpy(
                __import__("numpy").empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            ).dtype
            for name in self.input_names
        }
        self.output_dtypes = {
            key: torch.from_numpy(
                __import__("numpy").empty((), dtype=trt.nptype(self.engine.get_tensor_dtype(name)))
            ).dtype
            for key, name in self.output_by_key.items()
        }
        logging_path = os.environ.get("FDPOSE_REFINE_ENGINE", str(path))
        print(f"FoundationPose refiner: TensorRT engine {logging_path}", flush=True)

    def __call__(self, A, B):
        if A.shape != B.shape or A.ndim != 4:
            raise ValueError(
                f"Refiner expects matching NCHW A/B tensors, got {A.shape} and {B.shape}"
            )
        outputs = {"trans": [], "rot": []}
        caller_stream = torch.cuda.current_stream(A.device)
        self.stream.wait_stream(caller_stream)
        A.record_stream(self.stream)
        B.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            for start in range(0, A.shape[0], self.max_batch):
                inputs = {
                    "A": A[start : start + self.max_batch].to(self.input_dtypes["A"]).contiguous(),
                    "B": B[start : start + self.max_batch].to(self.input_dtypes["B"]).contiguous(),
                }
                for name, tensor in inputs.items():
                    if not self.context.set_input_shape(name, tuple(tensor.shape)):
                        raise RuntimeError(
                            f"TensorRT rejected shape for {name}: {tuple(tensor.shape)}"
                        )
                    if not self.context.set_tensor_address(name, tensor.data_ptr()):
                        raise RuntimeError(f"TensorRT could not bind input {name}")
                chunk_outputs = {}
                for key, name in self.output_by_key.items():
                    shape = tuple(self.context.get_tensor_shape(name))
                    tensor = torch.empty(shape, device=A.device, dtype=self.output_dtypes[key])
                    if not self.context.set_tensor_address(name, tensor.data_ptr()):
                        raise RuntimeError(f"TensorRT could not bind output {name}")
                    chunk_outputs[key] = tensor
                if not self.context.execute_async_v3(stream_handle=self.stream.cuda_stream):
                    raise RuntimeError("FoundationPose TensorRT refiner execution failed")
                for key, tensor in chunk_outputs.items():
                    outputs[key].append(tensor.float())
            result = {key: torch.cat(chunks, dim=0) for key, chunks in outputs.items()}
        caller_stream.wait_stream(self.stream)
        return result
