"""Run one A7/O6 grasp of a stationary DN110 on a reviewed tabletop fixture."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from linkerbot_log import event, session

from .grasp_cycle import CycleFailed, run_cycle


def run_hardware(path, execute):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile["stationary_fixture_validated"] is not True:
        raise ValueError("Validate the fixed tabletop fixture, calibration and swept path first")
    observation = profile["observation"]
    hardware = profile["hardware"]
    if list(observation.get("up_axis_base", [0, 0, 1])) != [0, 0, 1]:
        raise ValueError("The hardware lift requires calibrated Base_Link +Z up")
    minimum, commanded = observation["min_lift_m"], hardware["lift_height_m"]
    if not all(type(v) in (float, int) and math.isfinite(v) for v in (minimum, commanded)):
        raise ValueError("Specify finite measured and commanded lift distances in metres")
    if not 0 < minimum <= commanded:
        raise ValueError("Visual lift threshold must be positive and within commanded lift")
    from .grasp_observation import GraspObserver
    from .hardware_grasp import HardwareBackend

    with GraspObserver(observation, commanded_lift_m=commanded) as observer:
        target = observer.acquire()
        with HardwareBackend(hardware, target, execute=execute) as backend:
            if execute:
                return run_cycle(backend, observer)
            plan = backend.prepare()
            observer.check_target()
            return dict(outcome="preflight_only", target_sdk_pose=target, plan=plan)


def main(argv=None):
    with session("pipe_sorting.grasp", route="fixed"):
        return _main(argv)


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="backend", required=True)
    sim = commands.add_parser("sim", help="Execute the MuJoCo grasp and measure the pipe lift")
    sim.add_argument("--model", default=os.environ.get("A7_O6_MJCF"), help="Path to a7_o6_dn110.xml")
    hardware = commands.add_parser("hardware", help="Preflight or execute one supervised right-hand pick")
    hardware.add_argument("--config", required=True, help="Calibrated stationary-fixture JSON profile")
    hardware.add_argument("--execute", action="store_true", help="Command one physical lift and place back")
    args = parser.parse_args(argv)
    event("config", backend=args.backend, execute=bool(getattr(args, "execute", False)))
    try:
        if args.backend == "sim":
            from .mujoco_grasp import SimBackend

            if not args.model:
                parser.error("Pass --model or set A7_O6_MJCF")
            report = run_cycle(SimBackend(Path(args.model).expanduser()))
        else:
            report = run_hardware(args.config, args.execute)
    except CycleFailed as error:
        print(json.dumps(error.report, ensure_ascii=False), file=sys.stderr)
        return 130 if isinstance(error.__cause__, KeyboardInterrupt) else 1
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Grasp {args.backend}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
