"""Build the fixed-shape pipe YOLO TensorRT engine on the target machine."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "assets/weights/pipe_yolo/models"
INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 12, 8400)


def replace_file(path, data):
    """Publish a complete file, even if a reader already has the old file open."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=MODEL_DIR / "best_fp32.onnx")
    parser.add_argument(
        "--output", type=Path, help="engine path; defaults to best_<precision>.engine beside ONNX"
    )
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args(argv)
    output = args.output or args.onnx.with_name(f"best_{args.precision}.engine")
    if output.suffix.lower() != ".engine":
        parser.error("--output must end in .engine")

    import tensorrt as trt

    source = args.onnx.read_bytes()
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network()
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse(source):
        errors = "\n".join(
            str(onnx_parser.get_error(index)) for index in range(onnx_parser.num_errors)
        )
        raise RuntimeError(f"Cannot parse ONNX model {args.onnx}\n{errors}")
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise ValueError("Expected one input and one output")
    input_tensor, output_tensor = network.get_input(0), network.get_output(0)
    if tuple(input_tensor.shape) != INPUT_SHAPE or tuple(output_tensor.shape) != OUTPUT_SHAPE:
        raise ValueError(f"Expected input {INPUT_SHAPE} and output {OUTPUT_SHAPE}")
    if input_tensor.dtype != trt.float32 or output_tensor.dtype != trt.float32:
        raise ValueError("Expected FP32 model input and output")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    config.max_aux_streams = 0
    if args.precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        # Disable TF32 so FP32 runs can serve as a parity reference.
        config.clear_flag(trt.BuilderFlag.TF32)
    started = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build failed")
    engine = bytes(serialized)
    source_path = args.onnx.resolve()
    metadata = {
        "source_onnx": str(
            source_path.relative_to(ROOT) if source_path.is_relative_to(ROOT) else source_path
        ),
        "onnx_sha256": hashlib.sha256(source).hexdigest(),
        "engine_sha256": hashlib.sha256(engine).hexdigest(),
        "tensorrt": trt.__version__,
        "precision_policy": args.precision,
        "io_precision": "FP32",
        "input": INPUT_SHAPE,
        "output": OUTPUT_SHAPE,
        "build_seconds": time.perf_counter() - started,
        "architecture": platform.machine(),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    replace_file(output, engine)
    replace_file(
        output.with_suffix(".json"), (json.dumps(metadata, indent=2) + "\n").encode("utf-8")
    )
    print(json.dumps({"engine": str(output), **metadata}, indent=2))


if __name__ == "__main__":
    main()
