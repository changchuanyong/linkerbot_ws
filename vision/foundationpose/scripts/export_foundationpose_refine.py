#!/usr/bin/env python3
"""Export and build a dynamic-batch FP16 TensorRT FoundationPose refiner."""

import argparse
import json
from pathlib import Path
import statistics
import sys
import time
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundationpose", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, help="Defaults to the pinned upstream refiner checkpoint"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("var/engines/foundationpose_refine_fp16.engine")
    )
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--benchmark-iterations", type=int, default=80)
    parser.add_argument(
        "--max-abs-error",
        type=float,
        default=0.05,
        help="Fail the no-camera FP16 parity test above this maximum absolute output error",
    )
    args = parser.parse_args()
    if args.max_batch < 1 or args.benchmark_iterations < 1 or args.max_abs_error <= 0:
        parser.error(
            "max-batch and benchmark-iterations must be positive; max-abs-error must be positive"
        )
    root = args.foundationpose.resolve()
    sys.path.insert(0, str(root))
    from omegaconf import OmegaConf
    from learning.models.refine_network import RefineNet

    run = root / "weights/2023-10-28-18-33-37"
    cfg = OmegaConf.load(run / "config.yml")
    checkpoint = args.checkpoint or run / "model_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing FoundationPose refiner checkpoint: {checkpoint}")
    model = RefineNet(cfg=cfg, c_in=cfg.get("c_in", 4)).cuda().eval()
    state = torch.load(checkpoint, map_location="cuda", weights_only=False)
    model.load_state_dict(state.get("model", state))
    height, width = (int(x) for x in cfg["input_resize"])
    channels = int(cfg.get("c_in", 4))
    a = torch.zeros((1, channels, height, width), device="cuda", dtype=torch.float32)
    b = torch.zeros_like(a)
    onnx = args.output.with_suffix(".onnx")
    onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (a, b),
        onnx,
        input_names=["A", "B"],
        output_names=["trans", "rot"],
        opset_version=17,
        dynamic_axes={
            "A": {0: "batch"},
            "B": {0: "batch"},
            "trans": {0: "batch"},
            "rot": {0: "batch"},
        },
        dynamo=False,
    )

    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    onnx_parser = trt.OnnxParser(network, logger)
    if not onnx_parser.parse(onnx.read_bytes()):
        errors = "\n".join(str(onnx_parser.get_error(i)) for i in range(onnx_parser.num_errors))
        raise RuntimeError(f"TensorRT ONNX parse failed:\n{errors}")
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        tensor = network.get_input(i)
        shape = tuple(int(d) for d in tensor.shape)
        if len(shape) != 4 or shape[0] != -1:
            raise ValueError(f"Expected dynamic-batch NCHW input, got {tensor.name}: {shape}")
        one = (1, *shape[1:])
        optimum = (min(8, args.max_batch), *shape[1:])
        maximum = (args.max_batch, *shape[1:])
        accepted = profile.set_shape(tensor.name, one, optimum, maximum)
        # TensorRT 10.13 returns None on success; older bindings may return a bool.
        if accepted is False:
            raise RuntimeError(f"TensorRT rejected optimization profile for {tensor.name}")
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build the FoundationPose refiner engine")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(bytes(serialized))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/fdpose_perception"))
    from fdpose_perception.foundationpose_refine_trt import FoundationPoseRefineTRT

    backend = FoundationPoseRefineTRT(args.output)

    # Camera-free parity check at the tracking batch size, using deterministic synthetic crops.
    torch.manual_seed(1234)
    parity = {}
    test_batches = sorted({1, min(8, args.max_batch)})

    def synthetic_crop(batch):
        if channels != 6:
            raise ValueError(
                f"Expected the FoundationPose A/B refiner to use 6 channels, got {channels}"
            )
        # Match transform_batch(): normalized RGB [0,1] and object-centered XYZ in meters.
        rgb = torch.rand((batch, 3, height, width), device="cuda") * 0.25 + 0.375
        xyz = (torch.rand((batch, 3, height, width), device="cuda") - 0.5) * 0.12
        return torch.cat((rgb, xyz), dim=1)

    for batch in test_batches:
        test_a = synthetic_crop(batch)
        test_b = synthetic_crop(batch)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
            reference = {k: v.float() for k, v in model(test_a, test_b).items()}
        actual = backend(test_a, test_b)
        errors = {k: float((actual[k] - reference[k]).abs().max().item()) for k in reference}
        parity[str(batch)] = errors
        if max(errors.values()) > args.max_abs_error:
            raise RuntimeError(
                f"TensorRT FP16 parity failed for batch={batch}: {errors}; "
                f"limit={args.max_abs_error}"
            )

    def timed(call):
        for _ in range(10):
            call()
        torch.cuda.synchronize()
        samples = []
        for _ in range(args.benchmark_iterations):
            start = time.perf_counter()
            call()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1000)
        return {
            "p50_ms": round(statistics.median(samples), 3),
            "p95_ms": round(float(torch.tensor(samples).quantile(0.95).item()), 3),
        }

    sample_a = synthetic_crop(1)
    sample_b = synthetic_crop(1)
    with torch.inference_mode():
        pytorch_timing = timed(lambda: {k: v.float() for k, v in model(sample_a, sample_b).items()})
        tensorrt_timing = timed(lambda: backend(sample_a, sample_b))
    print(
        json.dumps(
            {
                "event": "refine_engine_camera_free_test",
                "engine": str(args.output),
                "tensorrt": trt.__version__,
                "precision": "FP16",
                "parity_max_abs_error": parity,
                "parity_limit": args.max_abs_error,
                "batch1_pytorch": pytorch_timing,
                "batch1_tensorrt": tensorrt_timing,
                "benchmark_iterations": args.benchmark_iterations,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
