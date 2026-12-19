#!/usr/bin/env python3
"""MuJoCo conveyor-belt grasp demo for LinkerBot A7 Lite + O6 hand.

The script preserves the tabletop demo's DLS arm IK and direct O6
closing, but replaces the static table with a conveyor assembly. A hollow pipe is
placed as a free rigid body on the belt by default, so it responds to hand
contact. Set a positive --conveyor-speed to move it with the belt; use
--static-pipe only for a stationary diagnostic.

Run from the linker-sim repository root with the MuJoCo venv active:
    python scripts/run_conveyor.py

Use --pipe-yaw-deg 90 for a horizontal pipe whose mouth direction is
perpendicular to belt travel (default 0 keeps its axis along belt travel).

Viewer keys:
    G  reset and run the arm approach + pipe grasp sequence
    R  reset robot, pipe, and conveyor to their initial state (belt stopped)
    O  open the hand

By default no windows open; external-view videos are written to outputs.
Use --gui for the viewer and a separate head-mounted RGB-D camera window.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
from pipe_collision import add_hollow_pipe_collision_geoms, write_hollow_pipe_obj as _write_hollow_pipe_obj

SIM_ROOT = REPO_ROOT.parent / "third_party/linker-sim-mujoco"
for _src in ("packages/linker-sim/src", "packages/linker-robot-assets/src"):
    _abs = str(SIM_ROOT / _src)
    if _abs not in sys.path:
        sys.path.insert(0, _abs)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="a7_lite_o6_dc", help="Workstation name")
    parser.add_argument("--grasp-library", type=Path, action="append", default=None,
                        help="Saved object-relative grasp library; repeat to combine libraries (default: bundled DN110 library, or both v6 families for pipe)")
    parser.add_argument("--object-model", choices=("pipe", "dn110mm-U009"),
                        help="Conveyor object geometry; DN110 mode uses the elbow collision model and its object-centric library")
    parser.add_argument("--object-settle-time", type=float, default=None,
                        help="Free dynamic settling duration before the first RGB-D track")
    parser.add_argument("--pose-source", choices=("rgbd", "simulation"), default="rgbd",
                        help="RGB-D perception, or explicitly labeled simulator-pose diagnostic for DN110")
    parser.add_argument("--rgbd-heuristic", action="store_true",
                        help="Use the legacy analytic RGB-D palm generator instead of saved grasp libraries")
    parser.add_argument("--library-candidate-limit", type=int, default=512,
                        help="Diverse, robust candidates retained per library before arm IK screening")
    parser.add_argument("--online-candidates-per-family", type=int, default=8,
                        help="Nearest candidates tested online per grasp-library family and pipe-mouth direction")
    parser.add_argument("--grasp-insertion-offset", type=float, default=None,
                        help="Extra axial insertion of library palm poses in meters; positive moves into the mouth")
    parser.add_argument("--validation-output", type=Path,
                        default=Path("outputs/conveyor_library_validation.json"))
    parser.add_argument("--grasp-cycles", type=int, default=0,
                        help="Total library grasp rounds, including failures: 0 repeats until stopped (default)")
    parser.add_argument("--arm-side", choices=("left", "right"), default="left")
    parser.add_argument("--conveyor-x", type=float, default=0.45, help="Conveyor center X (m)")
    parser.add_argument("--conveyor-y", type=float, default=0.0, help="Conveyor center Y (m)")
    parser.add_argument("--conveyor-top-z", type=float, default=0.90, help="Top surface height (m)")
    parser.add_argument("--conveyor-length", type=float, default=1.80,
                        help="Belt length along its travel axis (m)")
    parser.add_argument("--conveyor-width", type=float, default=0.55,
                        help="Belt width perpendicular to travel (m)")
    parser.add_argument("--conveyor-thickness", type=float, default=0.06, help="Belt deck thickness (m)")
    parser.add_argument("--conveyor-speed", type=float, default=0.06,
                        help="Belt surface speed (m/s; default 0.06 for dynamic grasping)")
    parser.add_argument("--conveyor-direction", choices=("+x", "-x", "+y", "-y"), default="+y",
                        help="Belt travel direction in world coordinates")
    parser.add_argument("--conveyor-stripes", type=int, default=0,
                        help="Number of visual belt slats; defaults to 0 for a plain belt")
    parser.add_argument("--camera-width", type=int, default=320,
                        help="Head camera image width (pixels)")
    parser.add_argument("--camera-height", type=int, default=240,
                        help="Head camera image height (pixels)")
    parser.add_argument("--camera-fovy", type=float, default=42.0,
                        help="Head camera vertical field of view (degrees)")
    parser.add_argument("--camera-display-fps", type=float, default=20.0,
                        help="Refresh rate of the independent RGB/Depth camera window")
    parser.add_argument("--camera-output-dir", type=Path, default=Path("outputs/conveyor_camera"),
                        help="Directory for the latest RGB/Depth .npy frames")
    parser.add_argument("--video-output", type=Path, default=Path("outputs/conveyor_grasp.mp4"),
                        help="Write all rounds and attempts to one external-view MP4")
    parser.add_argument("--rgbd-video-output", type=Path, default=Path("outputs/conveyor_rgbd.mp4"),
                        help="Write synchronized RGB and colorized-depth camera views to one MP4")
    parser.add_argument("--video-fps", type=int, default=30,
                        help="Recorded simulation video frame rate")
    parser.add_argument("--keep-belt-running", action="store_true",
                        help="Keep the conveyor running during hand closure too")
    parser.add_argument("--moving-object", dest="moving_object", action="store_true", default=True,
                        help="Keep the pipe as a free body so hand contact can move it (default)")
    parser.add_argument("--static-pipe", dest="moving_object", action="store_false",
                        help="Anchor the pipe for a stationary diagnostic grasp")
    parser.add_argument("--object-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Pipe center in world coordinates; default is in the mouth-grasp zone")
    parser.add_argument("--randomize-pipe-position", dest="randomize_pipe_position",
                        action="store_true", default=True,
                        help="Randomize pipe position on the belt at the start of each trial; retries keep the same pipe")
    parser.add_argument("--fixed-pipe-position", dest="randomize_pipe_position",
                        action="store_false",
                        help="Keep the pipe at its nominal conveyor position for debugging")
    parser.add_argument("--random-seed", type=int, default=None,
                        help="Seed for randomized pipe placement")
    parser.add_argument("--pipe-orientation", choices=("horizontal", "upright", "mixed"),
                        default="horizontal",
                        help="Spawn horizontal/upright pipes; mixed alternates each round (library mode)")
    parser.add_argument("--pipe-yaw-deg", type=float, default=0.,
                        help="Horizontal pipe axis yaw relative to belt travel; 90 places the pipe across the belt")
    parser.add_argument("--object-yaw-range-deg", type=float, nargs=2, default=None,
                        metavar=("MIN", "MAX"),
                        help="DN110: independently sample world-Z yaw each round; retries retain the same object")
    parser.add_argument("--pipe-position-jitter", type=float, nargs=2, default=(0.16, 0.45),
                        metavar=("LATERAL", "AXIAL"),
                        help="Uniform placement half-ranges across/along the belt in meters")
    parser.add_argument("--max-grasp-attempts", type=int, default=3,
                        help="Maximum vision-guided grasp attempts, including the first attempt")
    parser.add_argument("--intercept-wait-timeout", type=float, default=25.0,
                        help="Simulation seconds to wait for a reachable moving-pipe intercept per attempt")
    parser.add_argument("--intercept-recheck-interval", type=float, default=0.5,
                        help="Simulation seconds between RGB-D/intercept checks while waiting")
    parser.add_argument("--reach-schedule-horizon", type=float, default=4.0,
                        help="Search reach start times this many simulation seconds into the future")
    parser.add_argument("--reach-schedule-step", type=float, default=0.5,
                        help="Spacing of candidate future reach start times (simulation seconds)")
    parser.add_argument("--planning-wall-timeout", type=float, default=0.,
                        help="Per-attempt planning wall-time limit in seconds; 0 disables it")
    parser.add_argument("--vision-track-frames", type=int, default=5,
                        help="Visible RGB-D observations for each transport velocity estimate")
    parser.add_argument("--vision-track-interval", type=float, default=0.12,
                        help="Simulation seconds between velocity observations")
    parser.add_argument("--pipe-diameter", type=float, default=0.15,
                        help="Hollow pipe outer diameter (m); default 15 cm")
    parser.add_argument("--pipe-length", type=float, default=0.1,
                        help="Hollow pipe length along its axis (m); default 10 cm")
    parser.add_argument("--pipe-wall-thickness", type=float, default=0.006,
                        help="Physical thin-wall thickness for the hollow pipe (m)")
    parser.add_argument("--pipe-mass", type=float, default=0.10, help="Pipe mass (kg)")
    parser.add_argument("--grasp-orientation", choices=("mouth", "along-conveyor", "initial"),
                        default="mouth",
                        help="Palm pose: insert four fingers through the pipe mouth with the thumb outside (default), align with the conveyor, or preserve the initial wrist pose")
    parser.add_argument("--wrist-offset", type=float, nargs=3, default=None, metavar=("DX", "DY", "DZ"),
                        help="Optional wrist offset from pipe center in world coordinates; default centers the palm on the pipe mouth for four-finger insertion")
    parser.add_argument("--palm-wall-offset", type=float, default=0.015,
                        help="Radial palm-target offset toward the thumb-side pipe wall (m); default 15 mm")
    parser.add_argument("--start-arm-qpos", type=float, nargs=7, default=None,
                        metavar=("J1", "J2", "J3", "J4", "J5", "J6", "J7"),
                        help="Fixed initial A7 Lite arm joint angles in radians. Default: left [pi/2,0,0,0,0,0,0], right [-pi/2,0,0,0,0,0,0] (forward-horizontal starting pose).")
    parser.add_argument("--wrist-quat", type=float, nargs=4, default=None, metavar=("W", "X", "Y", "Z"),
                        help="Optional explicit target hand-wrist quaternion in world frame (wxyz); overrides --grasp-orientation")
    parser.add_argument("--approach-height", type=float, default=0.30, help="Clearance outward from the pipe mouth for the collision-free pre-grasp waypoint (m)")
    parser.add_argument("--approach-duration", type=float, default=1.5, help="Arm travel time to moving pre-grasp waypoint (s); 1.5 s is the verified reach-tracking baseline")
    parser.add_argument("--descent-duration", type=float, default=0.35, help="Moving descent time to grasp waypoint (s)")
    parser.add_argument("--lift-duration", type=float, default=1.5, help="Vertical lift duration (s)")
    parser.add_argument("--lift-height", type=float, default=0.10, help="Lift distance after closing (m)")
    parser.add_argument("--close-fraction", type=float, default=0.85, help="Hand travel fraction toward upper joint limits")
    parser.add_argument("--arm-damping", type=float, default=0.10, help="DLS damping lambda for waypoint IK")
    parser.add_argument("--ik-restarts", type=int, default=16, help="Deterministic IK initial seeds")
    parser.add_argument("--ik-max-iters", type=int, default=300, help="Maximum iterations per IK seed")
    parser.add_argument("--ik-pos-tol", type=float, default=0.008, help="IK position tolerance in meters")
    parser.add_argument("--ik-rot-tol", type=float, default=0.10, help="IK orientation tolerance in radians")
    parser.add_argument("--arm-kp", type=float, default=500.0,
                        help="Arm position-impedance stiffness (default 500 Nm/rad)")
    parser.add_argument("--arm-kd", type=float, default=25.0,
                        help="Arm joint damping for compliant contact (default 25 Nms/rad)")
    parser.add_argument("--arm-torque-limit", type=float, default=60.0,
                        help="Arm actuator torque limit per joint (Nm); 0 disables")
    parser.add_argument("--hand-kp", type=float, default=150.0,
                        help="Hand position-actuator stiffness before contact")
    parser.add_argument("--hand-kd", type=float, default=8.0,
                        help="Hand position-actuator damping before contact")
    parser.add_argument("--hand-contact-kp", type=float, default=60.0,
                        help="Legacy option; direct closure does not change gains on contact")
    parser.add_argument("--hand-contact-kd", type=float, default=3.0,
                        help="Legacy option; direct closure does not change gains on contact")
    parser.add_argument("--hand-close-speed", type=float, default=2.0,
                        help="Maximum commanded finger closing speed (rad/s)")
    parser.add_argument("--hand-close-timeout", type=float, default=3.0,
                        help="Maximum time allowed for direct hand closing (s)")
    parser.add_argument("--hand-contact-force-threshold", type=float, default=0.5,
                        help="Minimum current normal contact force for a finger to count as touching (N)")
    parser.add_argument("--contact-stop-fraction", type=float, default=0.85,
                        help="Minimum fraction of closing travel before contact can stop a finger")
    parser.add_argument("--contact-overtravel-fraction", type=float, default=0.08,
                        help="Additional closing travel after stable contact before holding that finger")
    parser.add_argument("--hand-contact-hold-time", type=float, default=0.25,
                        help="Settling time after contact-aware closing (s)")
    parser.add_argument("--hand-torque-limit", type=float, default=1.5,
                        help="Per-hand-joint generalized actuator force/torque cap; 0 disables")
    parser.add_argument("--dt", type=float, default=1.0 / 500.0)
    parser.add_argument("--decimation", type=int, default=4, help="Physics steps per control update")
    parser.add_argument("--speed", type=float, default=1.5, help="Playback speed multiplier; >1 is faster")
    parser.add_argument("--wait-for-key", action="store_true", help="Wait for G before starting")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", dest="headless", action="store_true", default=True,
                         help="Record without interactive windows (default)")
    display.add_argument("--gui", dest="headless", action="store_false", help="Open interactive windows")
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--no-realtime", dest="no_realtime", action="store_true", default=None,
                        help="Run as fast as possible (default without windows)")
    timing.add_argument("--realtime", dest="no_realtime", action="store_false",
                        help="Pace execution using --speed")
    args = parser.parse_args()
    if args.object_model is None:
        # Legacy cylinder-only options still select the cylinder when no model is named.
        cylinder = args.rgbd_heuristic or args.pipe_orientation != "horizontal" or args.grasp_library
        args.object_model = "pipe" if cylinder else "dn110mm-U009"
    if args.grasp_insertion_offset is None:
        args.grasp_insertion_offset = 0.0 if args.object_model == "dn110mm-U009" else .005
    if args.object_settle_time is not None and (not math.isfinite(args.object_settle_time) or args.object_settle_time < 0):
        parser.error("--object-settle-time must be finite and nonnegative")
    if args.object_model == "dn110mm-U009" and (args.rgbd_heuristic or args.pipe_orientation != "horizontal"):
        parser.error("DN110 requires its object-centric library and horizontal spawn mode")
    if args.rgbd_heuristic:
        if args.grasp_library:
            parser.error("--rgbd-heuristic cannot be combined with --grasp-library")
        args.grasp_library = None
    elif args.grasp_library is None:
        args.grasp_library = ([REPO_ROOT / "grasp_library/library.json"]
                              if args.object_model == "dn110mm-U009" else [
            REPO_ROOT / "grasp_library/pipe_od150_id138_length100_mass100g_o6_left_v6.json",
            REPO_ROOT / "grasp_library/pipe_thumb_inside_lift100_close65_v6.json",
        ])
    if args.library_candidate_limit < 1:
        parser.error("--library-candidate-limit must be positive")
    if args.online_candidates_per_family < 1:
        parser.error("--online-candidates-per-family must be positive")
    if args.no_realtime is None:
        args.no_realtime = args.headless
    if args.headless and args.wait_for_key:
        parser.error("--wait-for-key requires --gui")
    if args.pipe_orientation != "horizontal" and args.grasp_library is None:
        parser.error("--pipe-orientation upright/mixed requires --grasp-library (or the root launcher)")
    if not math.isfinite(args.pipe_yaw_deg):
        parser.error("--pipe-yaw-deg must be finite")
    if args.object_yaw_range_deg is not None:
        low, high = args.object_yaw_range_deg
        if args.object_model != "dn110mm-U009" or not (math.isfinite(low) and math.isfinite(high) and low <= high):
            parser.error("--object-yaw-range-deg requires DN110 and finite MIN <= MAX")
    if args.grasp_cycles is not None and args.grasp_cycles < 0:
        parser.error("--grasp-cycles must be nonnegative")
    if not math.isfinite(args.planning_wall_timeout) or args.planning_wall_timeout < 0:
        parser.error("--planning-wall-timeout must be finite and nonnegative")
    if args.vision_track_frames < 3 or not math.isfinite(args.vision_track_interval) or args.vision_track_interval <= 0:
        parser.error("Velocity tracking requires >=3 frames and a finite positive interval")
    if any(not math.isfinite(v) or v < 0 for v in args.pipe_position_jitter):
        parser.error("--pipe-position-jitter must be finite and nonnegative")
    if args.max_grasp_attempts < 1:
        parser.error("--max-grasp-attempts must be positive")
    return args


def _fmt(values) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def _xml_vec(values) -> str:
    return " ".join(f"{float(v):.6f}" for v in values)


class _CameraWindow:
    """Small independent GLFW window for side-by-side RGB and depth images."""

    _VERTEX_SHADER = """
        #version 330 core
        out vec2 texcoord;
        const vec2 POSITIONS[6] = vec2[6](
            vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
            vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
        );
        const vec2 UVS[6] = vec2[6](
            vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
            vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
        );
        void main() {
            gl_Position = vec4(POSITIONS[gl_VertexID], 0.0, 1.0);
            texcoord = UVS[gl_VertexID];
        }
    """
    _FRAGMENT_SHADER = """
        #version 330 core
        uniform sampler2D image_texture;
        in vec2 texcoord;
        out vec4 color;
        void main() {
            color = texture(image_texture, texcoord);
        }
    """

    def __init__(self, width: int, height: int):
        import glfw
        from OpenGL import GL

        self.glfw = glfw
        self.gl = GL
        if not glfw.init():
            raise RuntimeError("GLFW could not initialize an RGB-D window")
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        self.window = glfw.create_window(
            max(2, int(width) * 2), max(2, int(height)),
            "Linker Sim - Head Camera RGB | Depth",
            None,
            None,
        )
        if self.window is None:
            raise RuntimeError("GLFW could not create the RGB-D window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0)

        self.program = self._make_program()
        self.vao = GL.glGenVertexArrays(1)
        self.texture = GL.glGenTextures(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glUseProgram(self.program)
        GL.glUniform1i(GL.glGetUniformLocation(self.program, "image_texture"), 0)

    def _make_program(self) -> int:
        GL = self.gl

        def compile_shader(shader_type, source):
            shader = GL.glCreateShader(shader_type)
            GL.glShaderSource(shader, source)
            GL.glCompileShader(shader)
            if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
                message = GL.glGetShaderInfoLog(shader).decode("utf-8", "replace")
                GL.glDeleteShader(shader)
                raise RuntimeError(f"RGB-D window shader compilation failed: {message}")
            return shader

        vertex = compile_shader(GL.GL_VERTEX_SHADER, self._VERTEX_SHADER)
        fragment = compile_shader(GL.GL_FRAGMENT_SHADER, self._FRAGMENT_SHADER)
        program = GL.glCreateProgram()
        GL.glAttachShader(program, vertex)
        GL.glAttachShader(program, fragment)
        GL.glLinkProgram(program)
        GL.glDeleteShader(vertex)
        GL.glDeleteShader(fragment)
        if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
            message = GL.glGetProgramInfoLog(program).decode("utf-8", "replace")
            GL.glDeleteProgram(program)
            raise RuntimeError(f"RGB-D window shader linking failed: {message}")
        return program

    def update(self, rgb_frame: np.ndarray, depth_frame: np.ndarray, depth_to_rgb) -> bool:
        if self.window is None:
            return False
        glfw = self.glfw
        GL = self.gl
        if glfw.window_should_close(self.window):
            self.close()
            return False

        depth_frame_rgb = depth_to_rgb(depth_frame)
        image = np.concatenate((rgb_frame, depth_frame_rgb), axis=1)
        # OpenGL's texture origin is at the lower left; camera images use the
        # upper left origin.
        image = np.ascontiguousarray(np.flipud(image).astype(np.uint8, copy=False))
        glfw.make_context_current(self.window)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.texture)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D,
            0,
            GL.GL_RGB,
            image.shape[1],
            image.shape[0],
            0,
            GL.GL_RGB,
            GL.GL_UNSIGNED_BYTE,
            image,
        )
        framebuffer_width, framebuffer_height = glfw.get_framebuffer_size(self.window)
        GL.glViewport(0, 0, framebuffer_width, framebuffer_height)
        GL.glClearColor(0.04, 0.04, 0.04, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT)
        GL.glUseProgram(self.program)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        glfw.swap_buffers(self.window)
        glfw.poll_events()
        return not glfw.window_should_close(self.window)

    def close(self) -> None:
        if self.window is None:
            return
        try:
            self.glfw.make_context_current(self.window)
            self.gl.glDeleteTextures([self.texture])
            self.gl.glDeleteVertexArrays(1, [self.vao])
            self.gl.glDeleteProgram(self.program)
            self.glfw.destroy_window(self.window)
        except Exception:
            # The MuJoCo viewer may already have released the shared GLFW
            # platform while the main window is closing.
            pass
        finally:
            self.window = None


def _apply_scene_palette(mujoco, model) -> None:
    """Apply a readable palette to the robot and injected conveyor parts."""
    colors = {
        "base": np.array((0.15, 0.20, 0.27, 1.0), dtype=np.float32),
        # Keep both mirrored arms and both hands visually identical.
        "arm": np.array((0.13, 0.34, 0.58, 1.0), dtype=np.float32),
        "hand": np.array((0.93, 0.53, 0.20, 1.0), dtype=np.float32),
        "floor": np.array((0.72, 0.76, 0.79, 1.0), dtype=np.float32),
        # Match the real conveyor's green belt color.
        "belt": np.array((0.08, 0.30, 0.16, 1.0), dtype=np.float32),
        "leg": np.array((0.22, 0.29, 0.35, 1.0), dtype=np.float32),
        "roller": np.array((0.48, 0.58, 0.66, 1.0), dtype=np.float32),
        "slat": np.array((0.055, 0.22, 0.11, 1.0), dtype=np.float32),
        "rail": np.array((0.43, 0.53, 0.61, 1.0), dtype=np.float32),
        "pipe": np.array((0.94, 0.95, 0.97, 1.0), dtype=np.float32),
    }
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if geom_name == "demo_floor":
            color = colors["floor"]
        elif geom_name == "demo_conveyor_belt_geom":
            color = colors["belt"]
        elif "conveyor_leg" in geom_name:
            color = colors["leg"]
        elif "conveyor_roller" in geom_name:
            color = colors["roller"]
        elif "conveyor_slats" in geom_name:
            color = colors["slat"]
        elif "conveyor_rail" in geom_name:
            color = colors["rail"]
        elif (geom_name == "demo_pipe_visual_geom"
              or geom_name.startswith("demo_pipe_wall_")
              or geom_name.startswith("demo_pipe_rim_")):
            color = colors["pipe"]
        else:
            body_id = int(model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
            if body_name.startswith("base_"):
                color = colors["base"]
            elif body_name.startswith(("arm_left_", "arm_right_")):
                color = colors["arm"]
            elif body_name.startswith(("hand_left_", "hand_right_")):
                color = colors["hand"]
            else:
                continue
        model.geom_rgba[geom_id, :] = color


def _camera_xyaxes(camera_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Return MuJoCo camera x/y axes aimed at a world-space target."""
    forward = np.asarray(target_pos, dtype=np.float64) - np.asarray(camera_pos, dtype=np.float64)
    forward /= np.linalg.norm(forward) + 1e-12
    world_up = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    x_axis = np.cross(forward, world_up)
    x_axis /= np.linalg.norm(x_axis) + 1e-12
    y_axis = np.cross(x_axis, forward)
    y_axis /= np.linalg.norm(y_axis) + 1e-12
    return np.concatenate((x_axis, y_axis))


def _mujoco_supports_surfacevel(mujoco) -> bool:
    """MuJoCo geom.surfacevel was introduced in MuJoCo 3.11."""
    try:
        parts = str(mujoco.__version__).split(".")
        major, minor = int(parts[0]), int(parts[1])
        return (major, minor) >= (3, 11)
    except Exception:
        return False


def _build_scene_xml(
    source_xml: Path,
    *,
    conveyor_x: float,
    conveyor_y: float,
    conveyor_top_z: float,
    conveyor_length: float,
    conveyor_width: float,
    conveyor_thickness: float,
    conveyor_speed: float,
    conveyor_direction: str,
    conveyor_stripes: int,
    camera_fovy: float,
    surfacevel_supported: bool,
    object_pos: tuple[float, float, float],
    pipe_diameter: float,
    pipe_length: float,
    pipe_wall_thickness: float,
    pipe_mass: float,
    pipe_yaw_deg: float = 0.,
) -> tuple[Path, Path]:
    """Inject a conveyor, moving visual slats, and a free hollow pipe."""
    tree = ET.parse(source_xml)
    root = tree.getroot()
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError(f"No <worldbody> found in {source_xml}")

    # Give the default viewer a softer studio look. Keep the lighting in the
    # scene XML so the GUI, RGB-D renderer, and saved video share one palette.
    visual = root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        root.insert(list(root).index(worldbody), visual)
    visual_global = visual.find("global")
    if visual_global is None:
        visual_global = ET.SubElement(visual, "global")
    visual_global.set("azimuth", "135")
    visual_global.set("elevation", "-24")
    headlight = visual.find("headlight")
    if headlight is None:
        headlight = ET.SubElement(visual, "headlight")
    headlight.set("ambient", "0.30 0.33 0.38")
    headlight.set("diffuse", "0.68 0.70 0.74")
    headlight.set("specular", "0.22 0.22 0.22")
    rgba = visual.find("rgba")
    if rgba is None:
        rgba = ET.SubElement(visual, "rgba")
    rgba.set("haze", "0.62 0.72 0.82 1")

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    if asset.find("texture[@name='demo_skybox']") is None:
        ET.SubElement(asset, "texture", {
            "name": "demo_skybox", "type": "skybox", "builtin": "gradient",
            "rgb1": "0.62 0.74 0.84", "rgb2": "0.12 0.20 0.31",
            "width": "512", "height": "512",
        })

    # A broad, soft key light and a cool fill lift the arm and belt details.
    ET.SubElement(worldbody, "light", {
        "name": "demo_key_light", "pos": "0.1 -1.5 3.2",
        "dir": "0.05 0.40 -1", "diffuse": "0.78 0.80 0.84",
        "ambient": "0.12 0.13 0.15", "specular": "0.24 0.24 0.24",
        "castshadow": "true",
    })
    ET.SubElement(worldbody, "light", {
        "name": "demo_fill_light", "pos": "-1.5 1.0 2.4",
        "dir": "0.35 -0.25 -1", "diffuse": "0.38 0.48 0.60",
        "ambient": "0.05 0.06 0.08", "specular": "0.08 0.08 0.08",
    })

    # The A7 workstation keeps the torso/head mesh in base_base_link. Attach a
    # single forward-facing camera to that body so it follows the robot head.
    base_body = root.find(".//body[@name='base_base_link']")
    if base_body is not None:
        base_pos = np.fromstring(base_body.get("pos", "0 0 0"), sep=" ")
        # Aim above the configured object/grasp area. Aiming directly at
        # z=conveyor_top_z makes a head-mounted camera look almost straight
        # down from this robot.
        camera_target = np.array(
            # Keep the optical axis centered on the robot's forward plane.
            # Using object_pos[1] here would yaw the head camera sideways when
            # the pipe starts on an offset part of the belt.
            (object_pos[0], conveyor_y, conveyor_top_z + 0.60),
            dtype=np.float64,
        )
        camera_z = float(base_pos[2] + 0.82)
        # Put the lens toward the front of the head mesh instead of inside its
        # center, which prevents the robot's own face from blocking the view.
        camera_world = np.array((0.12, 0.0, camera_z), dtype=np.float64)
        camera_local = camera_world - base_pos
        ET.SubElement(
            base_body,
            "camera",
            {
                "name": "demo_head_camera",
                "pos": _xml_vec(camera_local),
                "xyaxes": _xml_vec(_camera_xyaxes(camera_world, camera_target)),
                "fovy": f"{float(camera_fovy):.4f}",
            },
        )

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "demo_floor",
            "type": "plane",
            "pos": "0 0 0",
            "size": "3 3 0.1",
            "rgba": "0.72 0.76 0.79 1",
            "friction": "1.0 0.005 0.0001",
        },
    )

    half_l = conveyor_length / 2.0
    half_w = conveyor_width / 2.0
    half_t = conveyor_thickness / 2.0
    motion_axis = 0 if conveyor_direction[-1] == "x" else 1
    direction_sign = 1.0 if conveyor_direction[0] == "+" else -1.0
    lateral_axis = 1 - motion_axis
    center = np.array([conveyor_x, conveyor_y], dtype=np.float64)

    def xy_from_motion_lateral(motion_coord: float, lateral_coord: float) -> str:
        xy = center.copy()
        xy[motion_axis] = motion_coord
        xy[lateral_axis] = lateral_coord
        return f"{xy[0]:.6f} {xy[1]:.6f}"

    belt_size = [half_w, half_w, half_t]
    belt_size[motion_axis] = half_l
    # belt_size is already laid out in world X/Y order, so the deck must stay
    # unrotated. Rotating it again for the +Y layout would make the long deck
    # axis run across the belt instead of along its travel direction.
    belt_quat = "1 0 0 0"

    # The collision deck is stationary. Its surface velocity makes it behave
    # like a conveyor without translating the whole collision geometry.
    belt_attrs = {
        "name": "demo_conveyor_belt_geom",
        "type": "box",
        "pos": f"{conveyor_x:.6f} {conveyor_y:.6f} {conveyor_top_z - half_t:.6f}",
        "size": _xml_vec(belt_size),
        "quat": belt_quat,
        "rgba": "0.08 0.30 0.16 1",
        "friction": "1.6 0.02 0.001",
        "solref": "0.004 1",
        "solimp": "0.95 0.99 0.001",
        "condim": "4",
        "contype": "1",
        "conaffinity": "1",
    }
    if surfacevel_supported:
        surface_velocity = np.zeros(6, dtype=np.float64)
        surface_velocity[motion_axis] = direction_sign * conveyor_speed
        belt_attrs["surfacevel"] = _xml_vec(
            surface_velocity
        )
    ET.SubElement(worldbody, "geom", belt_attrs)

    # Slim non-colliding edge rails give the belt a finished industrial frame
    # without changing the pipe's contact surface or its reachable workspace.
    rail_half_width = 0.012
    rail_half_height = 0.012
    rail_size = [0.0, 0.0, rail_half_height]
    rail_size[motion_axis] = half_l
    rail_size[lateral_axis] = rail_half_width
    for side in (-1, 1):
        lateral = float(center[lateral_axis]) + side * (half_w + rail_half_width)
        ET.SubElement(worldbody, "geom", {
            "name": f"demo_conveyor_rail_{'left' if side < 0 else 'right'}",
            "type": "box",
            "pos": f"{xy_from_motion_lateral(float(center[motion_axis]), lateral)} "
                   f"{conveyor_top_z + rail_half_height:.6f}",
            "size": _xml_vec(rail_size),
            "rgba": "0.43 0.53 0.61 1",
            "contype": "0", "conaffinity": "0", "group": "1",
        })

    # Four short support legs keep the deck above the floor.
    leg_width = 0.035
    leg_top = conveyor_top_z - conveyor_thickness - 0.02
    leg_height = max(0.12, leg_top) / 2.0
    leg_center_z = leg_height
    for sx in (-1, 1):
        for sy in (-1, 1):
            motion_offset = sx * (half_l - 0.06) if motion_axis == 0 else sy * (half_l - 0.06)
            lateral_offset = sy * (half_w + 0.035) if motion_axis == 0 else sx * (half_w + 0.035)
            ET.SubElement(
                worldbody,
                "geom",
                {
                    "name": f"demo_conveyor_leg_{'p' if sx > 0 else 'm'}{'p' if sy > 0 else 'm'}",
                    "type": "box",
                    "pos": f"{xy_from_motion_lateral(float(center[motion_axis]) + motion_offset, float(center[lateral_axis]) + lateral_offset)} {leg_center_z:.6f}",
                    "size": f"{leg_width:.6f} {leg_width:.6f} {leg_height:.6f}",
                "rgba": "0.22 0.29 0.35 1",
                    "contype": "1",
                    "conaffinity": "1",
                },
            )

    # Decorative end rollers (visual only; belt motion is supplied by surfacevel).
    roller_radius = min(0.035, conveyor_thickness * 0.55)
    roller_quat = (
        "0.707107 0.707107 0 0" if motion_axis == 0
        else "0.707107 0 0.707107 0"
    )
    for side in (-1, 1):
        roller_motion = float(center[motion_axis]) + side * (half_l - roller_radius)
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"demo_conveyor_roller_{'in' if side < 0 else 'out'}",
                "type": "cylinder",
                "pos": f"{xy_from_motion_lateral(roller_motion, float(center[lateral_axis]))} {conveyor_top_z - roller_radius:.6f}",
                "quat": roller_quat,
                "size": f"{roller_radius:.6f} {half_w:.6f}",
                "rgba": "0.48 0.58 0.66 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # Mocap slats are visual-only. They scroll to make belt motion obvious in
    # the viewer; physical object transport comes from surfacevel.
    stripe_count = max(0, int(conveyor_stripes))
    stripe_pitch = conveyor_length / max(1, stripe_count)
    for i in range(stripe_count):
        stripe_motion = float(center[motion_axis]) - half_l + i * stripe_pitch
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"demo_conveyor_slats_{i:02d}",
                "mocap": "true",
                "pos": f"{xy_from_motion_lateral(stripe_motion, float(center[lateral_axis]))} {conveyor_top_z + 0.0008:.6f}",
            },
        )
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"demo_conveyor_slats_geom_{i:02d}",
                "type": "box",
                "size": _xml_vec(
                    [
                        0.0045 if motion_axis == 0 else max(0.01, half_w - 0.012),
                        max(0.01, half_w - 0.012) if motion_axis == 0 else 0.0045,
                        0.00035,
                    ]
                ),
                "rgba": "0.055 0.22 0.11 1",
                "contype": "0",
                "conaffinity": "0",
            },
        )

    # A mocap triad marks the desired palm origin and orientation. It is
    # visual-only and is updated from the RGB-D grasp candidate at runtime.
    target_marker = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "demo_palm_target_marker",
            "mocap": "true",
            "pos": _xml_vec(object_pos),
            "quat": "1 0 0 0",
        },
    )
    marker_geoms = (
        ("origin", "sphere", "0 0 0", "1 0 0 0", "0.025", "1.0 0.8 0.0 1.0"),
        ("x", "capsule", "0.07 0 0", "0.707107 0 0.707107 0", "0.005 0.07", "0.95 0.12 0.12 1.0"),
        ("y", "capsule", "0 0.07 0", "0.707107 -0.707107 0 0", "0.005 0.07", "0.12 0.9 0.2 1.0"),
        ("z", "capsule", "0 0 0.07", "1 0 0 0", "0.005 0.07", "0.15 0.45 1.0 1.0"),
    )
    for suffix, geom_type, pos, quat, size, rgba in marker_geoms:
        ET.SubElement(
            target_marker,
            "geom",
            {
                "name": f"demo_palm_target_{suffix}",
                "type": geom_type,
                "pos": pos,
                "quat": quat,
                "size": size,
                "rgba": rgba,
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
            },
        )

    pipe_radius = pipe_diameter / 2.0
    pipe_half_length = pipe_length / 2.0
    pipe_inner_radius = pipe_radius - pipe_wall_thickness
    pipe_mesh_fd, pipe_mesh_name = tempfile.mkstemp(
        prefix="linker_conveyor_pipe_", suffix=".obj", dir=source_xml.parent
    )
    os.close(pipe_mesh_fd)
    pipe_mesh_path = Path(pipe_mesh_name)
    _write_hollow_pipe_obj(
        pipe_mesh_path,
        outer_radius=pipe_radius,
        inner_radius=pipe_inner_radius,
        half_length=pipe_half_length,
    )
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "mesh",
        {"name": "demo_pipe_visual_mesh", "file": str(pipe_mesh_path)},
    )

    # MuJoCo cylinders use local Z as their axis. Start along signed belt
    # travel, then apply the independent horizontal pipe yaw.
    half_sqrt_two = math.sqrt(0.5)
    pipe_quat = (
        (half_sqrt_two, 0.0, direction_sign * half_sqrt_two, 0.0)
        if motion_axis == 0
        else (half_sqrt_two, -direction_sign * half_sqrt_two, 0.0, 0.0)
    )
    yaw_half = math.radians(pipe_yaw_deg) / 2
    pipe_quat = _quat_mul((math.cos(yaw_half), 0., 0., math.sin(yaw_half)), pipe_quat)
    pipe = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "demo_pipe",
            "pos": _xml_vec(object_pos),
            "quat": _xml_vec(pipe_quat),
        },
    )
    ET.SubElement(pipe, "freejoint", {"name": "demo_pipe_free"})
    ET.SubElement(
        pipe,
        "geom",
        {
            "name": "demo_pipe_visual_geom",
            "type": "mesh",
            "mesh": "demo_pipe_visual_mesh",
            "rgba": "0.94 0.95 0.97 1",
            # The mesh is render-only; mass and all contact geometry belong to
            # the thin-wall box facets below. Otherwise MuJoCo also assigns
            # this convexified visual mesh a default-density mass.
            "mass": "0",
            "contype": "0",
            "conaffinity": "0",
            "group": "1",
        },
    )
    # Both the conveyor demo and free-hand pose scanner use this exact shared
    # faceted wall-and-rim collision model; a hollow mesh would be convexified
    # and incorrectly fill the bore.
    add_hollow_pipe_collision_geoms(
        pipe,
        radius=pipe_radius,
        half_length=pipe_half_length,
        wall_thickness=pipe_wall_thickness,
        mass=pipe_mass,
        name_prefix="demo_pipe",
    )

    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(
        equality,
        "weld",
        {
            "name": "demo_pipe_static_anchor",
            "body1": "world",
            "body2": "demo_pipe",
            "solref": "0.004 1",
            "solimp": "0.95 0.99 0.001",
        },
    )

    fd, tmp_name = tempfile.mkstemp(
        prefix="linker_conveyor_", suffix=".xml", dir=source_xml.parent
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    tree.write(tmp_path, encoding="utf-8", xml_declaration=True)
    return tmp_path, pipe_mesh_path


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_rotate(q, v):
    qv = (q[1], q[2], q[3])
    # v' = v + 2*w*(q_xyz x v) + 2*(q_xyz x (q_xyz x v))
    cross1 = (
        qv[1] * v[2] - qv[2] * v[1],
        qv[2] * v[0] - qv[0] * v[2],
        qv[0] * v[1] - qv[1] * v[0],
    )
    cross2 = (
        qv[1] * cross1[2] - qv[2] * cross1[1],
        qv[2] * cross1[0] - qv[0] * cross1[2],
        qv[0] * cross1[1] - qv[1] * cross1[0],
    )
    return tuple(v[i] + 2.0 * (q[0] * cross1[i] + cross2[i]) for i in range(3))


def _world_to_root_position(model, data, root_body_id: int, world_pos):
    root_pos = data.xpos[root_body_id].copy()
    root_quat = data.xquat[root_body_id].copy()  # wxyz
    q_inv = (root_quat[0], -root_quat[1], -root_quat[2], -root_quat[3])
    delta = tuple(float(world_pos[i] - root_pos[i]) for i in range(3))
    return _quat_rotate(q_inv, delta)


def _world_to_root_quaternion(model, data, root_body_id: int, world_quat):
    root_quat = data.xquat[root_body_id].copy()
    q_inv = (root_quat[0], -root_quat[1], -root_quat[2], -root_quat[3])
    return _quat_mul(q_inv, world_quat)


def _body_descendants(model, root_body_id: int) -> set[int]:
    out = set()
    for body_id in range(model.nbody):
        current = body_id
        while current > 0:
            if current == root_body_id:
                out.add(body_id)
                break
            current = int(model.body_parentid[current])
    return out


def _count_hand_object_contacts(mujoco, model, data, hand_body_ids: set[int], object_geom_ids: set[int]) -> int:
    count = 0
    for i in range(data.ncon):
        contact = data.contact[i]
        g1, g2 = int(contact.geom1), int(contact.geom2)
        if g1 in object_geom_ids and int(model.geom_bodyid[g2]) in hand_body_ids:
            count += 1
        elif g2 in object_geom_ids and int(model.geom_bodyid[g1]) in hand_body_ids:
            count += 1
    return count



def _finger_key_from_joint_name(name: str) -> str | None:
    """Infer the O6 finger from an actuated joint name."""
    value = name.lower().replace("-", "_").replace(":", "_")
    tokens = set(part for part in value.split("_") if part)
    if "thumb" in tokens or "pollex" in tokens:
        return "thumb"
    if "index" in tokens or "forefinger" in tokens:
        return "index"
    if "middle" in tokens or "mid" in tokens:
        return "middle"
    if "ring" in tokens:
        return "ring"
    if "pinky" in tokens or "little" in tokens:
        return "pinky"
    return None


def _build_finger_joint_groups(joint_names: list[str]) -> dict[str, list[int]]:
    """Map actuated hand-joint indices to the five O6 fingers.

    O6's usual six-actuator order is thumb(2), index, middle, ring, pinky.
    That ordering is used only as a fallback when joint names contain no
    recognizable finger labels.
    """
    groups = {name: [] for name in ("thumb", "index", "middle", "ring", "pinky")}
    unknown = []
    for index, joint_name in enumerate(joint_names):
        finger = _finger_key_from_joint_name(joint_name)
        if finger is None:
            unknown.append(joint_name)
        else:
            groups[finger].append(index)

    if unknown and all(not values for values in groups.values()) and len(joint_names) == 6:
        return {
            "thumb": [0, 1],
            "index": [2],
            "middle": [3],
            "ring": [4],
            "pinky": [5],
        }

    if unknown:
        raise RuntimeError(
            "Cannot map O6 actuated joints to fingers from their names. "
            f"Unrecognized joints: {unknown}; all joints: {joint_names}"
        )

    missing = [finger for finger, indices in groups.items() if not indices]
    if missing:
        raise RuntimeError(
            f"Could not identify these O6 finger joint groups: {missing}. "
            f"Actuated joints: {joint_names}"
        )
    return groups


def _body_depths(model) -> list[int]:
    depths = [0] * model.nbody
    for body_id in range(1, model.nbody):
        parent = int(model.body_parentid[body_id])
        depths[body_id] = depths[parent] + 1
    return depths


def _build_finger_body_map(
    model,
    hand_body_ids: set[int],
    hand_joint_mj_ids: list[int],
    finger_joint_groups: dict[str, list[int]],
) -> dict[int, str]:
    """Assign each hand body to its most specific actuated-finger ancestor."""
    depths = _body_depths(model)
    descendants_by_finger: dict[str, list[tuple[int, set[int]]]] = {}
    for finger, indices in finger_joint_groups.items():
        roots = []
        for index in indices:
            joint_id = int(hand_joint_mj_ids[index])
            root_body = int(model.jnt_bodyid[joint_id])
            roots.append((root_body, _body_descendants(model, root_body)))
        descendants_by_finger[finger] = roots

    body_to_finger: dict[int, str] = {}
    for body_id in hand_body_ids:
        candidates = []
        for finger, roots in descendants_by_finger.items():
            for root_body, descendants in roots:
                if body_id in descendants:
                    candidates.append((depths[root_body], finger))
        if candidates:
            # The deepest active-joint ancestor is the most specific owner.
            candidates.sort(key=lambda item: item[0], reverse=True)
            body_to_finger[body_id] = candidates[0][1]
    return body_to_finger


def _contacting_finger_forces(
    mujoco,
    model,
    data,
    object_geom_ids: set[int],
    body_to_finger: dict[int, str],
) -> dict[str, float]:
    """Return maximum normal contact force against the pipe for each finger."""
    forces: dict[str, float] = {}
    wrench = np.zeros(6, dtype=np.float64)
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        if geom1 in object_geom_ids:
            other_geom = geom2
        elif geom2 in object_geom_ids:
            other_geom = geom1
        else:
            continue

        other_body = int(model.geom_bodyid[other_geom])
        finger = body_to_finger.get(other_body)
        if finger is None:
            continue

        wrench[:] = 0.0
        mujoco.mj_contactForce(model, data, contact_id, wrench)
        normal_force = abs(float(wrench[0]))
        if normal_force > forces.get(finger, 0.0):
            forces[finger] = normal_force
    return forces


def _configure_joint_torque_limits(robot, model, joint_ids, torque_limit: float) -> int:
    """Cap actuator output in joint torque, accounting for actuator gear."""
    if torque_limit <= 0.0:
        return 0

    limited_count = 0
    joint_columns = joint_ids.detach().cpu().numpy().reshape(-1).astype(int).tolist()
    joint_to_actuator = getattr(robot, "_actuator_for_joint", {})
    all_joint_ids = getattr(robot, "_joint_mj_ids", [])

    for column in joint_columns:
        if column < 0 or column >= len(all_joint_ids):
            continue
        mj_joint_id = int(all_joint_ids[column])
        actuator_id = joint_to_actuator.get(mj_joint_id)
        if actuator_id is None or actuator_id < 0:
            continue

        gear = np.asarray(model.actuator_gear[actuator_id], dtype=np.float64)
        gear_norm = float(np.linalg.norm(gear[:3]))
        if gear_norm < 1e-9:
            gear_norm = float(np.linalg.norm(gear))
        if gear_norm < 1e-9:
            continue

        actuator_force_limit = float(torque_limit) / gear_norm
        # Never relax a tighter force limit already defined by the asset MJCF.
        if bool(model.actuator_forcelimited[actuator_id]):
            existing = np.asarray(
                model.actuator_forcerange[actuator_id], dtype=np.float64
            )
            existing_limit = float(min(abs(existing[0]), abs(existing[1])))
            if existing_limit > 0.0:
                actuator_force_limit = min(actuator_force_limit, existing_limit)
        model.actuator_forcelimited[actuator_id] = True
        model.actuator_forcerange[actuator_id, 0] = -actuator_force_limit
        model.actuator_forcerange[actuator_id, 1] = actuator_force_limit
        limited_count += 1

    return limited_count


def _quat_conjugate_np(q):
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_axis_angle_np(q):
    """Shortest axis-angle representation of a wxyz quaternion."""
    q = np.asarray(q, dtype=np.float64)
    q = q / (np.linalg.norm(q) + 1e-12)
    if q[0] < 0.0:
        q = -q
    sin_half = float(np.linalg.norm(q[1:]))
    if sin_half < 1e-9:
        return 2.0 * q[1:]
    angle = 2.0 * math.atan2(sin_half, float(np.clip(q[0], -1.0, 1.0)))
    return q[1:] * (angle / sin_half)


def _solve_arm_ik_qpos(
    mujoco,
    model,
    data,
    robot,
    *,
    arm_role: str,
    hand_frame: str,
    joint_names: list[str],
    target_pos_root,
    target_quat_root,
    damping: float,
    max_iters: int,
    restarts: int,
    pos_tol: float,
    rot_tol: float,
):
    """Solve a wrist pose offline with multi-start DLS, without stepping physics.

    The returned vector is the arm's actuated joint qpos in manifest order.
    The MuJoCo state is restored before returning.
    """
    target_pos = np.asarray(target_pos_root, dtype=np.float64)
    target_quat = np.asarray(target_quat_root, dtype=np.float64)
    target_quat /= np.linalg.norm(target_quat) + 1e-12

    joint_mj_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in joint_names
    ]
    if any(jid < 0 for jid in joint_mj_ids):
        missing = [n for n, jid in zip(joint_names, joint_mj_ids) if jid < 0]
        raise KeyError(f"Arm joints missing from MJCF: {missing}")
    qadr = np.asarray([model.jnt_qposadr[j] for j in joint_mj_ids], dtype=np.int32)
    dadr = np.asarray([model.jnt_dofadr[j] for j in joint_mj_ids], dtype=np.int32)
    limited = np.asarray([bool(model.jnt_limited[j]) for j in joint_mj_ids])
    ranges = np.asarray([model.jnt_range[j] for j in joint_mj_ids], dtype=np.float64)

    qpos_saved = data.qpos.copy()
    qvel_saved = data.qvel.copy()
    q_start = qpos_saved[qadr].copy()
    lo = ranges[:, 0].copy()
    hi = ranges[:, 1].copy()

    def clamp_q(q):
        out = np.asarray(q, dtype=np.float64).copy()
        out[limited] = np.clip(out[limited], lo[limited] + 1e-5, hi[limited] - 1e-5)
        return out

    def evaluate(q):
        data.qpos[qadr] = q
        data.qvel[dadr] = 0.0
        mujoco.mj_forward(model, data)
        pose = robot.ee_pose_b(hand_frame)[0].detach().cpu().numpy().astype(np.float64)
        pos_err = target_pos - pose[:3]
        q_err = np.asarray(_quat_mul(target_quat, _quat_conjugate_np(pose[3:7])), dtype=np.float64)
        rot_err = _quat_axis_angle_np(q_err)
        cost = float(np.linalg.norm(pos_err) + 0.25 * np.linalg.norm(rot_err))
        return cost, pos_err, rot_err

    seeds = [q_start.copy()]
    # The all-zero A7 Lite arm is close to a straight, poorly-conditioned pose.
    # Add elbow-bent seeds so DLS does not get trapped at that singularity.
    if len(q_start) == 7:
        seed_offsets = [
            [0.45, -0.55, 0.15, 0.95, 0.00, -0.40, 0.00],
            [0.45,  0.55, -0.15, -0.95, 0.00,  0.40, 0.00],
            [-0.45, -0.55, -0.15, 0.95, 0.00, -0.40, 0.00],
            [-0.45,  0.55, 0.15, -0.95, 0.00, 0.40, 0.00],
            [0.70, -0.80, 0.25, 1.20, 0.00, -0.50, 0.00],
            [0.70,  0.80, -0.25, -1.20, 0.00, 0.50, 0.00],
        ]
        for offset in seed_offsets:
            seeds.append(clamp_q(q_start + np.asarray(offset, dtype=np.float64)))

    rng = np.random.default_rng(17)
    random_count = max(0, int(restarts) - len(seeds))
    for _ in range(random_count):
        q_rand = q_start.copy()
        for i in range(len(q_rand)):
            if limited[i]:
                # Sample away from hard stops; keep a reproducible seed set.
                q_rand[i] = rng.uniform(lo[i] + 0.18 * (hi[i] - lo[i]), hi[i] - 0.18 * (hi[i] - lo[i]))
        seeds.append(q_rand)

    best = None
    best_cost = float("inf")
    best_errors = (float("inf"), float("inf"))
    try:
        for seed in seeds[:max(1, int(restarts))]:
            q = clamp_q(seed)
            lam = max(float(damping), 1e-4)
            for _ in range(max(1, int(max_iters))):
                cost, pos_err, rot_err = evaluate(q)
                pos_norm = float(np.linalg.norm(pos_err))
                rot_norm = float(np.linalg.norm(rot_err))
                if cost < best_cost:
                    best_cost = cost
                    best = q.copy()
                    best_errors = (pos_norm, rot_norm)
                if pos_norm <= pos_tol and rot_norm <= rot_tol:
                    return q.copy(), pos_norm, rot_norm

                J = robot.jacobian(arm_role, hand_frame)[0].detach().cpu().numpy().astype(np.float64)
                rot_weight = 0.25
                Jw = J.copy()
                Jw[3:, :] *= rot_weight
                error = np.concatenate([pos_err, rot_err * rot_weight])
                A = Jw @ Jw.T + (lam * lam) * np.eye(6, dtype=np.float64)
                try:
                    dq = Jw.T @ np.linalg.solve(A, error)
                except np.linalg.LinAlgError:
                    lam = min(lam * 4.0, 2.0)
                    continue

                dq_norm = float(np.linalg.norm(dq))
                if dq_norm > 0.20:
                    dq *= 0.20 / dq_norm

                accepted = False
                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    q_try = clamp_q(q + alpha * dq)
                    cost_try, _, _ = evaluate(q_try)
                    if cost_try < cost - 1e-8:
                        q = q_try
                        lam = max(float(damping) * 0.5, lam * 0.8)
                        accepted = True
                        break
                if not accepted:
                    lam = min(lam * 2.0, 2.0)
                    if lam >= 2.0:
                        break
    finally:
        data.qpos[:] = qpos_saved
        data.qvel[:] = qvel_saved
        mujoco.mj_forward(model, data)

    if best is None:
        raise RuntimeError("IK solver did not produce a candidate solution")
    pos_norm, rot_norm = best_errors
    if pos_norm > max(0.025, pos_tol * 3.0) or rot_norm > max(0.30, rot_tol * 3.0):
        raise RuntimeError(
            "No reachable wrist solution found: "
            f"position residual={pos_norm * 1000:.1f} mm, "
            f"orientation residual={math.degrees(rot_norm):.1f} deg. "
            "Move the pipe closer to the robot or adjust --wrist-offset / --wrist-quat."
        )
    return best, pos_norm, rot_norm


def _main() -> None:
    args = _parse_args()
    os.environ["MUJOCO_GL"] = "egl" if args.headless else "glfw"
    if not (0.0 < args.close_fraction <= 1.0):
        raise ValueError("--close-fraction must be in (0, 1]")
    if args.decimation < 1 or args.speed <= 0:
        raise ValueError("--decimation must be >= 1 and --speed must be > 0")
    if min(args.pipe_diameter, args.pipe_length, args.pipe_mass) <= 0:
        raise ValueError("pipe diameter, length, and mass must be positive")
    if args.palm_wall_offset < 0:
        raise ValueError("--palm-wall-offset must be non-negative")
    if args.pipe_wall_thickness <= 0 or 2.0 * args.pipe_wall_thickness >= args.pipe_diameter:
        raise ValueError("pipe wall thickness must be positive and less than its radius")
    if min(args.conveyor_length, args.conveyor_width, args.conveyor_thickness) <= 0:
        raise ValueError("conveyor dimensions must be positive")
    if args.pipe_diameter + 0.02 > args.conveyor_width:
        raise ValueError("pipe diameter needs at least 2 cm clearance within the conveyor width")
    if args.pipe_length > args.conveyor_length:
        raise ValueError("pipe length cannot exceed the conveyor length")
    if args.conveyor_speed < 0:
        raise ValueError("--conveyor-speed must be non-negative")
    if args.conveyor_stripes < 0:
        raise ValueError("--conveyor-stripes must be non-negative")
    if args.camera_width < 16 or args.camera_height < 16:
        raise ValueError("camera image dimensions must be at least 16 pixels")
    if not (1.0 <= args.camera_fovy < 179.0):
        raise ValueError("--camera-fovy must be in [1, 179) degrees")
    if args.camera_display_fps <= 0:
        raise ValueError("--camera-display-fps must be positive")
    if min(args.approach_duration, args.descent_duration, args.lift_duration) <= 0:
        raise ValueError("arm waypoint durations must be positive")
    if args.hand_close_speed <= 0 or args.hand_close_timeout <= 0:
        raise ValueError("hand close speed and timeout must be positive")
    if args.hand_contact_force_threshold <= 0 or args.hand_contact_hold_time < 0:
        raise ValueError("hand contact threshold must be positive and hold time non-negative")
    if args.max_grasp_attempts < 1:
        raise ValueError("maximum grasp attempts must be positive")
    if not math.isfinite(args.intercept_wait_timeout) or args.intercept_wait_timeout < 0:
        raise ValueError("intercept wait timeout must be finite and nonnegative")
    if not math.isfinite(args.intercept_recheck_interval) or args.intercept_recheck_interval <= 0:
        raise ValueError("intercept recheck interval must be finite and positive")
    if not math.isfinite(args.reach_schedule_horizon) or args.reach_schedule_horizon < 0:
        raise ValueError("reach schedule horizon must be finite and nonnegative")
    if not math.isfinite(args.reach_schedule_step) or args.reach_schedule_step <= 0:
        raise ValueError("reach schedule step must be finite and positive")
    if not all(math.isfinite(v) and v >= 0 for v in args.pipe_position_jitter):
        raise ValueError("--pipe-position-jitter must contain finite non-negative half-ranges")
    if not (0.0 < args.contact_stop_fraction <= 1.0):
        raise ValueError("contact stop fraction must be in (0, 1]")
    if not (0.0 <= args.contact_overtravel_fraction <= 1.0):
        raise ValueError("contact overtravel fraction must be in [0, 1]")
    if args.video_fps <= 0:
        raise ValueError("video frame rate must be positive")
    if min(args.arm_kp, args.arm_kd, args.arm_torque_limit) < 0:
        raise ValueError("arm impedance gains and torque limit must be non-negative")
    if args.hand_contact_kp < 0 or args.hand_contact_kd < 0 or args.hand_torque_limit < 0:
        raise ValueError("hand contact gains and torque limit must be non-negative")

    import mujoco
    import mujoco.viewer as mjv
    import numpy as np
    import torch

    if not (SIM_ROOT / "packages/linker-sim/src/linker_sim/registry.py").is_file():
        raise FileNotFoundError("Run python tools/fetch_vendor_deps.py --sim-only --with-conveyor")
    from linker_sim.backends.mujoco.backend import MujocoBackendCfg, MujocoSimBackend
    from linker_sim.registry import load as load_workstation

    arm_role = f"arm_{args.arm_side}"
    hand_role = f"hand_{args.arm_side}"
    hand_frame = f"{hand_role}:wrist_mount"

    handle = load_workstation(args.robot)
    if handle.mjcf_path is None:
        raise FileNotFoundError(
            f"{args.robot}: workstation MJCF missing. Run the linker-robot-assets composer first."
        )
    if hand_frame not in handle.frames:
        raise KeyError(
            f"{hand_frame!r} not in workstation frames. Available: {list(handle.frames)}"
        )

    pipe_radius = float(args.pipe_diameter) / 2.0
    motion_axis = 0 if args.conveyor_direction[-1] == "x" else 1
    direction_sign = 1.0 if args.conveyor_direction[0] == "+" else -1.0
    motion_unit = np.zeros(3, dtype=np.float64)
    motion_unit[motion_axis] = 1.0
    pipe_axis = direction_sign * motion_unit
    yaw = math.radians(args.pipe_yaw_deg)
    pipe_axis = np.array([math.cos(yaw) * pipe_axis[0] - math.sin(yaw) * pipe_axis[1],
                          math.sin(yaw) * pipe_axis[0] + math.cos(yaw) * pipe_axis[1], 0.])
    # Use the end of the pipe facing the selected arm. The palm enters at the
    # mouth center so the four fingers can extend into the hollow interior;
    # the thumb remains outside the pipe.
    mouth_unit = pipe_axis * (1.0 if args.arm_side == "left" else -1.0)
    vertical = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    thumb_out_unit = np.cross(pipe_axis, vertical)
    thumb_out_norm = float(np.linalg.norm(thumb_out_unit))
    if thumb_out_norm < 1e-8:
        raise ValueError("Pipe axis must be horizontal for the mouth grasp")
    thumb_out_unit /= thumb_out_norm
    if args.arm_side == "left":
        thumb_out_unit *= -1.0
    if args.wrist_offset is None:
        # Default wrist location is at the center of the pipe mouth.
        wrist_offset = mouth_unit * (float(args.pipe_length) / 2.0 + 0.015)
    else:
        wrist_offset = np.asarray(args.wrist_offset, dtype=np.float64)
    if wrist_offset.shape != (3,):
        raise ValueError("--wrist-offset must contain exactly 3 values")
    # The deck geom is unrotated in either layout. Its local surface velocity
    # therefore follows the requested world X/Y direction in both cases.
    surfacevel_supported = _mujoco_supports_surfacevel(mujoco)
    if args.conveyor_speed > 0 and not surfacevel_supported:
        raise RuntimeError("Moving-belt physics requires MuJoCo >= 3.11 (geom.surfacevel)")
    if args.object_pos is not None:
        object_pos = tuple(args.object_pos)
    else:
        object_center = np.array(
            (args.conveyor_x, args.conveyor_y, args.conveyor_top_z + pipe_radius),
            dtype=np.float64,
        )
        if motion_axis == 1:
            # Center the shortened pipe along the conveyor and leave both
            # end openings available for an axial insertion grasp.
            lateral_offset = min(0.15, args.conveyor_width / 2.0 - pipe_radius - 0.01)
            object_center[0] -= lateral_offset
            object_center[motion_axis] -= direction_sign * .35
        else:
            # Preserve the original X-axis layout when explicitly requested.
            object_center -= direction_sign * 0.375 * motion_unit
            lateral_offset = min(0.15, args.conveyor_width / 2.0 - pipe_radius - 0.01)
            object_center[1] += (lateral_offset if args.arm_side == "left" else -lateral_offset)
        object_pos = tuple(float(v) for v in object_center)
    object_pos = tuple(float(v) for v in object_pos)

    scene_xml, pipe_mesh_path = _build_scene_xml(
        handle.mjcf_path,
        conveyor_x=args.conveyor_x,
        conveyor_y=args.conveyor_y,
        conveyor_top_z=args.conveyor_top_z,
        conveyor_length=args.conveyor_length,
        conveyor_width=args.conveyor_width,
        conveyor_thickness=args.conveyor_thickness,
        conveyor_speed=args.conveyor_speed,
        conveyor_direction=args.conveyor_direction,
        conveyor_stripes=args.conveyor_stripes,
        camera_fovy=args.camera_fovy,
        surfacevel_supported=surfacevel_supported,
        object_pos=object_pos,
        pipe_diameter=args.pipe_diameter,
        pipe_length=args.pipe_length,
        pipe_wall_thickness=args.pipe_wall_thickness,
        pipe_mass=args.pipe_mass,
        pipe_yaw_deg=args.pipe_yaw_deg,
    )

    if args.object_model == "dn110mm-U009":
        from conveyor_dn110 import replace_scene_object, resting_position
        object_pos = resting_position(object_pos, args.pipe_yaw_deg, args.conveyor_top_z)
        replace_scene_object(scene_xml, object_pos, args.pipe_yaw_deg)

    try:
        backend = MujocoSimBackend(
            MujocoBackendCfg(
                workstations={"robot": args.robot},
                num_envs=1,
                dt=args.dt,
                device="cpu",
                scene_xml=str(scene_xml),
            )
        )
    finally:
        # MuJoCo has compiled the model; keep the checkout clean.
        scene_xml.unlink(missing_ok=True)
        pipe_mesh_path.unlink(missing_ok=True)

    model, data = backend._model, backend._data
    _apply_scene_palette(mujoco, model)
    robot = backend.robots["robot"]
    frame_body_name = handle.frames[hand_frame]
    hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, frame_body_name)
    object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "demo_pipe")
    pipe_wall_geom_ids = set()
    pipe_rim_geom_ids = set()
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if geom_name.startswith("demo_pipe_wall_"):
            pipe_wall_geom_ids.add(geom_id)
        elif geom_name.startswith("demo_pipe_rim_"):
            pipe_rim_geom_ids.add(geom_id)
    pipe_geom_ids = pipe_wall_geom_ids | pipe_rim_geom_ids
    pipe_geom_id = min(pipe_geom_ids) if pipe_geom_ids else -1
    belt_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "demo_conveyor_belt_geom")
    object_freejoint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "demo_pipe_free")
    pipe_anchor_eq_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_EQUALITY, "demo_pipe_static_anchor"
    )
    root_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, handle.base_link)
    if min(hand_body_id, object_body_id, pipe_geom_id, belt_geom_id, object_freejoint_id,
           pipe_anchor_eq_id, root_body_id) < 0:
        raise RuntimeError("Could not resolve hand, pipe, conveyor belt, free joint, or robot-root IDs")
    expected_wall_geoms = 1521 if args.object_model == "dn110mm-U009" else 128
    expected_rim_geoms = 0 if args.object_model == "dn110mm-U009" else 2 * expected_wall_geoms
    if (len(pipe_wall_geom_ids) != expected_wall_geoms
            or len(pipe_rim_geom_ids) != expected_rim_geoms):
        raise RuntimeError(
            "Incomplete pipe collision geometry: expected "
            f"{expected_wall_geoms} collision geoms and {expected_rim_geoms} rim geoms, got "
            f"{len(pipe_wall_geom_ids)} and {len(pipe_rim_geom_ids)}"
        )
    for geom_id in pipe_geom_ids:
        if (int(model.geom_contype[geom_id]) == 0
                or int(model.geom_conaffinity[geom_id]) == 0
                or int(model.geom_bodyid[geom_id]) != object_body_id):
            geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
            raise RuntimeError(
                f"Pipe collision geom {geom_name} is disabled or detached from demo_pipe"
            )
    object_free_dof_adr = int(model.jnt_dofadr[object_freejoint_id])
    object_free_qpos_adr = int(model.jnt_qposadr[object_freejoint_id])
    pipe_placement_rng = np.random.default_rng(args.random_seed)
    pipe_placement_state = {"round": 0, "orientation": "horizontal"}
    belt_slats_mocap_ids = []
    for i in range(args.conveyor_stripes):
        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"demo_conveyor_slats_{i:02d}"
        )
        if body_id >= 0:
            mocap_id = int(model.body_mocapid[body_id])
            if mocap_id >= 0:
                belt_slats_mocap_ids.append(mocap_id)
    palm_marker_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "demo_palm_target_marker"
    )
    palm_marker_mocap_id = (
        int(model.body_mocapid[palm_marker_body_id]) if palm_marker_body_id >= 0 else -1
    )
    if palm_marker_mocap_id < 0:
        raise RuntimeError("Could not resolve visual palm target marker")
    if surfacevel_supported and not hasattr(model, "geom_surfacevel"):
        raise RuntimeError(
            "MuJoCo reports >=3.11 but this build has no geom_surfacevel field. "
            "Please check the installed MuJoCo package."
        )

    camera_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_CAMERA, "demo_head_camera"
    )
    if camera_id < 0:
        raise RuntimeError("Could not resolve the head camera")
    camera_renderer = mujoco.Renderer(
        model, height=args.camera_height, width=args.camera_width
    )
    video_renderer = mujoco.Renderer(model, height=480, width=640)
    video_camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(video_camera)
    video_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    video_camera.lookat[:] = np.array(
        [args.conveyor_x, args.conveyor_y, args.conveyor_top_z + 0.38],
        dtype=np.float64,
    )
    video_camera.distance = 2.30
    video_camera.azimuth = 135.0
    video_camera.elevation = -24.0
    video_options = mujoco.MjvOption()
    video_options.geomgroup[5] = 1
    video_state = {"writer": None, "path": None, "rgbd_writer": None,
                   "rgbd_path": None, "elapsed": 0.0, "frames": 0}
    camera_save_dir = Path(args.camera_output_dir)
    if not camera_save_dir.is_absolute():
        camera_save_dir = REPO_ROOT / camera_save_dir
    camera_save_dir.mkdir(parents=True, exist_ok=True)
    camera_state = {
        "window": None,
        "step_count": 0,
        "period_steps": max(1, int(round(1.0 / (args.dt * args.camera_display_fps)))),
        "printed": False,
        "display_error_reported": False,
        "capture_error_reported": False,
    }

    def depth_to_rgb(depth: np.ndarray) -> np.ndarray:
        depth = np.asarray(depth, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > 0.0)
        normalized = np.clip((depth - 0.20) / (3.0 - 0.20), 0.0, 1.0)
        normalized[~valid] = 1.0
        # Near objects are warm; distant/background pixels are dark blue.
        red = (255.0 * (1.0 - normalized)).astype(np.uint8)
        green = (180.0 * (1.0 - np.abs(normalized - 0.5) * 2.0)).clip(0, 255).astype(np.uint8)
        blue = (255.0 * normalized).astype(np.uint8)
        return np.stack((red, green, blue), axis=-1)

    def capture_video_frame() -> None:
        writer = video_state["writer"]
        if writer is None:
            return
        video_renderer.update_scene(data, camera=video_camera, scene_option=video_options)
        frame = np.asarray(video_renderer.render(), dtype=np.uint8)
        if "round_label" in video_state:
            from PIL import Image, ImageDraw
            annotated = Image.fromarray(frame)
            draw = ImageDraw.Draw(annotated)
            draw.rectangle((8, 8, 475, 32), fill=(22, 30, 40))
            draw.text((15, 14), video_state["round_label"], fill=(245, 245, 245))
            frame = np.asarray(annotated)
        writer.send(np.ascontiguousarray(frame))
        rgbd_writer = video_state["rgbd_writer"]
        if rgbd_writer is not None:
            from PIL import Image, ImageDraw
            rgb_frame, depth_frame = capture_camera_frames()
            depth_rgb = depth_to_rgb(depth_frame)
            rgbd_frame = np.concatenate((rgb_frame, depth_rgb), axis=1)
            canvas = Image.fromarray(rgbd_frame)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, 320, 22), fill=(22, 30, 40))
            draw.rectangle((320, 0, 640, 22), fill=(22, 30, 40))
            draw.text((8, 6), "RGB", fill=(245, 245, 245))
            draw.text((328, 6), "Depth (colorized)", fill=(245, 245, 245))
            rgbd_writer.send(np.ascontiguousarray(canvas))
        video_state["frames"] += 1

    def start_video_recording() -> None:
        # Keep a single MP4 open across candidate attempts and randomized cycles.
        if video_state["writer"] is not None:
            return
        import imageio_ffmpeg

        output_path = Path(args.video_output)
        if not output_path.is_absolute():
            output_path = REPO_ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base_path = output_path
        suffix = 2
        while output_path.exists():
            output_path = base_path.with_name(
                f"{base_path.stem}_{suffix}{base_path.suffix}"
            )
            suffix += 1
        writer = imageio_ffmpeg.write_frames(
            str(output_path),
            (640, 480),
            fps=args.video_fps,
            codec="libx264",
            quality=8,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        video_state["writer"] = writer
        video_state["path"] = output_path
        rgbd_output = Path(args.rgbd_video_output)
        if not rgbd_output.is_absolute():
            rgbd_output = REPO_ROOT / rgbd_output
        rgbd_output.parent.mkdir(parents=True, exist_ok=True)
        rgbd_base = rgbd_output
        rgbd_suffix = 2
        while rgbd_output.exists():
            rgbd_output = rgbd_base.with_name(
                f"{rgbd_base.stem}_{rgbd_suffix}{rgbd_base.suffix}"
            )
            rgbd_suffix += 1
        rgbd_writer = imageio_ffmpeg.write_frames(
            str(rgbd_output), (args.camera_width * 2, args.camera_height),
            fps=args.video_fps, codec="libx264", quality=8,
            output_params=["-movflags", "+faststart"],
        )
        rgbd_writer.send(None)
        video_state["rgbd_writer"] = rgbd_writer
        video_state["rgbd_path"] = rgbd_output
        video_state["elapsed"] = 0.0
        video_state["frames"] = 0
        capture_video_frame()
        print(f"[video] recording external view to {output_path}", flush=True)
        print(f"[video] recording RGB-D view to {rgbd_output}", flush=True)

    def finish_video_recording() -> None:
        writer = video_state["writer"]
        output_path = video_state["path"]
        rgbd_writer = video_state["rgbd_writer"]
        rgbd_path = video_state["rgbd_path"]
        video_state["writer"] = None
        video_state["path"] = None
        video_state["rgbd_writer"] = None
        video_state["rgbd_path"] = None
        if writer is not None:
            writer.close()
            print(f"[video] saved {output_path}", flush=True)
        if rgbd_writer is not None:
            rgbd_writer.close()
            print(f"[video] saved {rgbd_path}", flush=True)

    def capture_camera_frames() -> tuple[np.ndarray, np.ndarray]:
        # Target markers are visualization aids, not part of the sensor scene.
        camera_options = mujoco.MjvOption()
        camera_options.geomgroup[5] = 0
        for geom_id in range(model.ngeom):
            if int(model.geom_bodyid[geom_id]) == palm_marker_body_id:
                model.geom_group[geom_id] = 5
        camera_renderer.disable_depth_rendering()
        camera_renderer.update_scene(data, camera=camera_id, scene_option=camera_options)
        rgb_frame = np.asarray(camera_renderer.render(), dtype=np.uint8).copy()
        camera_renderer.enable_depth_rendering()
        camera_renderer.update_scene(data, camera=camera_id, scene_option=camera_options)
        depth_frame = np.asarray(camera_renderer.render(), dtype=np.float32).copy()
        return rgb_frame, depth_frame

    def estimate_object_world_from_camera() -> np.ndarray:
        """Detect the white pipe and fit its visible cylindrical surface in RGB-D."""
        from conveyor_library_grasp import pipe_pixel_mask
        rgb_frame, depth_frame = capture_camera_frames()
        mask = pipe_pixel_mask(rgb_frame, depth_frame)
        if not np.any(mask):
            raise RuntimeError(
                "camera could not segment the white pipe; check camera framing or lighting"
            )

        height, width = depth_frame.shape
        y_pixels, x_pixels = np.nonzero(mask)
        depth = depth_frame[y_pixels, x_pixels]
        focal_y = (height * 0.5) / math.tan(math.radians(args.camera_fovy) * 0.5)
        focal_x = focal_y  # MuJoCo perspective pixels are square.
        center_x = (width - 1.0) * 0.5
        center_y = (height - 1.0) * 0.5
        camera_points = np.column_stack(
            (
                (x_pixels - center_x) * depth / focal_x,
                (center_y - y_pixels) * depth / focal_y,
                -depth,
            )
        )
        rotation = data.cam_xmat[camera_id].reshape(3, 3)
        world_points = data.cam_xpos[camera_id] + camera_points @ rotation.T

        motion_center = (args.conveyor_x, args.conveyor_y)[motion_axis]
        lateral_center = (args.conveyor_x, args.conveyor_y)[1 - motion_axis]
        motion_values = world_points[:, motion_axis]
        lateral_values = world_points[:, 1 - motion_axis]
        on_belt = (
            (np.abs(motion_values - motion_center) <= args.conveyor_length / 2.0 + 0.08)
            & (np.abs(lateral_values - lateral_center) <= args.conveyor_width / 2.0 + 0.08)
            & (world_points[:, 2] >= args.conveyor_top_z - 0.08)
            & (world_points[:, 2] <= args.conveyor_top_z + 0.30)
        )
        if not np.any(on_belt):
            raise RuntimeError(
                "camera saw white pixels, but none were on the conveyor workspace"
            )
        pipe_points = world_points[on_belt]
        if len(pipe_points) < 20:
            raise RuntimeError(
                f"camera found only {len(pipe_points)} valid pipe pixels; cannot fit a center"
            )

        # The visible pipe pixels lie on the near surface, so their median is
        # biased toward the camera by roughly one pipe radius. Fit a circle to
        # the RGB-D points in the cross-section perpendicular to the known
        # conveyor-aligned pipe axis, and use the point-cloud median only for
        # the coordinate along the pipe.
        pipe_axis_unit = pipe_axis / (np.linalg.norm(pipe_axis) + 1e-12)
        surface_center = np.median(pipe_points, axis=0)
        view_direction = data.cam_xpos[camera_id] - surface_center
        view_direction -= pipe_axis_unit * float(np.dot(view_direction, pipe_axis_unit))
        view_norm = float(np.linalg.norm(view_direction))
        if view_norm < 1e-8:
            raise RuntimeError("camera view is parallel to the pipe axis; cannot fit its cross-section")
        basis_u = view_direction / view_norm
        basis_v = np.cross(pipe_axis_unit, basis_u)
        basis_v /= np.linalg.norm(basis_v) + 1e-12
        radial_points = np.column_stack((pipe_points @ basis_u, pipe_points @ basis_v))
        fit_matrix = np.column_stack(
            (2.0 * radial_points[:, 0], 2.0 * radial_points[:, 1], np.ones(len(radial_points)))
        )
        fit_rhs = np.sum(radial_points * radial_points, axis=1)
        fit_x, fit_y, fit_constant = np.linalg.lstsq(fit_matrix, fit_rhs, rcond=None)[0]
        fitted_radius = math.sqrt(max(0.0, fit_constant + fit_x * fit_x + fit_y * fit_y))
        axis_coordinate = float(np.median(pipe_points @ pipe_axis_unit))
        if 0.5 * pipe_radius <= fitted_radius <= 1.5 * pipe_radius:
            observed = (
                basis_u * fit_x
                + basis_v * fit_y
                + pipe_axis_unit * axis_coordinate
            )
            radius_source = f"RGB-D fit {fitted_radius:.3f} m"
        else:
            # The robot can occlude most of the pipe after the approach, which
            # leaves a short surface arc and makes an unconstrained circle fit
            # ill-conditioned. Keep localization alive with the known model
            # radius and move the visible-surface median back toward the pipe
            # center along the camera's projected viewing direction.
            observed = surface_center - basis_u * pipe_radius
            radius_source = (
                f"nominal {pipe_radius:.3f} m (RGB-D fit {fitted_radius:.3f} m rejected)"
            )
        observed[2] = args.conveyor_top_z + pipe_radius
        print(
            f"[camera] fitted pipe center: {_fmt(observed)} m; "
            f"radius source={radius_source}",
            flush=True,
        )
        return observed

    def update_camera_display(force: bool = False) -> None:
        # Headless perception captures RGB-D on demand. Avoid rendering and
        # writing a second stream merely to refresh a nonexistent window.
        if args.headless:
            return
        camera_state["step_count"] += 1
        if not force and camera_state["step_count"] % camera_state["period_steps"]:
            return

        try:
            rgb_frame, depth_frame = capture_camera_frames()
        except Exception as exc:
            # Camera rendering is auxiliary. A lost GL/EGL context must not
            # take down the physics loop or the interactive viewer.
            if not camera_state["capture_error_reported"]:
                print(
                    f"[camera] RGB-D capture failed; disabling camera updates: {exc}",
                    flush=True,
                )
                camera_state["capture_error_reported"] = True
            camera_state["window"] = None
            return

        np.save(camera_save_dir / "rgb.npy", rgb_frame)
        np.save(camera_save_dir / "depth.npy", depth_frame)

        camera_window = camera_state["window"]
        if camera_window is not None:
            try:
                window_open = camera_window.update(rgb_frame, depth_frame, depth_to_rgb)
            except Exception as exc:
                # GLFW contexts are thread-local. In some EGL setups the
                # passive MuJoCo viewer invalidates the second window's
                # context during swap; preserve saved frames and simulation.
                window_open = False
                if not camera_state["display_error_reported"]:
                    print(
                        f"[camera] RGB-D window failed and will be disabled; "
                        f"frames will still be saved: {exc}",
                        flush=True,
                    )
                    camera_state["display_error_reported"] = True
            if not window_open:
                camera_state["window"] = None
                try:
                    camera_window.close()
                except Exception:
                    pass
        if not camera_state["printed"]:
            display_status = (
                "independent head RGB/Depth window active"
                if camera_state["window"] is not None
                else "independent RGB/Depth window unavailable; frames saved"
            )
            print(
                f"[camera] {display_status}; latest frames saved to {camera_save_dir}",
                flush=True,
            )
            camera_state["printed"] = True

    if args.object_model == "dn110mm-U009":
        print(f"[grasp] compiled DN110 elbow: {len(pipe_geom_ids)} native convex collision pieces; "
              f"mass={model.body_mass[object_body_id]:.10f} kg; walls and rims included", flush=True)
    else:
        print(
        f"[grasp] compiled {args.object_model}: "
        f"outer diameter={args.pipe_diameter:.3f} m, inner diameter="
        f"{args.pipe_diameter - 2.0 * args.pipe_wall_thickness:.3f} m, "
        f"length={args.pipe_length:.3f} m; collision geoms: "
        f"{len(pipe_wall_geom_ids)} side-wall + {len(pipe_rim_geom_ids)} mouth-rim",
        flush=True,
        )

    arm_joint_names = list(handle.joints[arm_role])
    arm_ids = robot.actuated_joint_ids_of(arm_role)
    arm_mj_joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in arm_joint_names
    ]
    arm_qpos_adr = np.asarray([model.jnt_qposadr[j] for j in arm_mj_joint_ids], dtype=np.int32)
    arm_dof_adr = np.asarray([model.jnt_dofadr[j] for j in arm_mj_joint_ids], dtype=np.int32)
    robot.write_gains(arm_role, args.arm_kp, args.arm_kd)
    arm_limited_actuators = _configure_joint_torque_limits(
        robot, model, arm_ids, args.arm_torque_limit
    )

    hand_ids = robot.actuated_joint_ids_of(hand_role)
    hand_joint_names = list(handle.joints[hand_role])
    if len(hand_joint_names) != int(hand_ids.numel()):
        raise RuntimeError(
            f"Hand joint manifest has {len(hand_joint_names)} joints but controller "
            f"exposes {int(hand_ids.numel())} actuated joints"
        )
    hand_mj_joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in hand_joint_names
    ]
    if any(jid < 0 for jid in hand_mj_joint_ids):
        missing = [name for name, jid in zip(hand_joint_names, hand_mj_joint_ids) if jid < 0]
        raise KeyError(f"Hand joints missing from MuJoCo model: {missing}")
    hand_qpos_adr = np.asarray(
        [model.jnt_qposadr[jid] for jid in hand_mj_joint_ids], dtype=np.int32
    )
    hand_dof_adr = np.asarray(
        [model.jnt_dofadr[jid] for jid in hand_mj_joint_ids], dtype=np.int32
    )

    lower, upper = robot.actuated_joint_limits_of(hand_role)
    lower_np = lower.detach().cpu().numpy()
    upper_np = upper.detach().cpu().numpy()
    open_target = lower_np + 0.03 * (upper_np - lower_np)
    close_target = lower_np + args.close_fraction * (upper_np - lower_np)
    robot.write_gains(hand_role, args.hand_kp, args.hand_kd)
    hand_body_ids = _body_descendants(model, hand_body_id)

    finger_joint_groups = _build_finger_joint_groups(hand_joint_names)
    finger_body_to_group = _build_finger_body_map(
        model, hand_body_ids, hand_mj_joint_ids, finger_joint_groups
    )
    if not finger_body_to_group:
        raise RuntimeError(
            "Could not associate O6 finger bodies with actuated finger joints; "
            "finger contact reporting cannot be enabled."
        )
    limited_actuators = _configure_joint_torque_limits(
        robot, model, hand_ids, args.hand_torque_limit
    )
    if (args.arm_torque_limit > 0 and arm_limited_actuators != len(arm_ids)) or (
        args.hand_torque_limit > 0 and limited_actuators != len(hand_ids)
    ):
        raise RuntimeError("Incomplete simulated actuator mapping. Check the conveyor backend patch.")
    print(
        "[grasp] O6 finger joint groups: "
        + ", ".join(
            f"{finger}={[hand_joint_names[i] for i in indices]}"
            for finger, indices in finger_joint_groups.items()
        ),
        flush=True,
    )
    if args.hand_torque_limit > 0:
        print(
            f"[grasp] hand actuator torque cap: {args.hand_torque_limit:.2f} Nm "
            f"({limited_actuators}/{len(hand_joint_names)} actuators limited)",
            flush=True,
        )
        if limited_actuators != len(hand_joint_names):
            print(
                "[grasp] WARNING: some hand actuators could not be force-limited; "
                "check hand-actuator mappings before trusting contact forces.",
                flush=True,
            )
    print(
        f"[control] compliant position control: arm kp={args.arm_kp:.1f}, "
        f"joint damping={args.arm_kd:.1f}, torque cap={args.arm_torque_limit:.1f} Nm "
        f"({arm_limited_actuators}/{len(arm_joint_names)} actuators limited)",
        flush=True,
    )

    def set_hand_target(target) -> None:
        if library_runtime.get("hand_target") is not None:
            library_runtime["hand_target"](target)
            return
        target_t = torch.as_tensor(target, dtype=torch.float32).reshape(1, -1)
        robot.set_joint_position_target(target_t, joint_ids=hand_ids)

    library_runtime = {}
    control_dt = args.dt * args.decimation / args.speed

    conveyor_state = {"speed": 0.0, "travel": 0.0}

    def set_conveyor_speed(speed: float) -> None:
        """Set the conveyor surface speed; positive speed follows --conveyor-direction."""
        speed = max(0.0, float(speed))
        conveyor_state["speed"] = speed
        if surfacevel_supported:
            # surfacevel is geom-local; this deck has identity rotation.
            model.geom_surfacevel[belt_geom_id, :] = 0.0
            model.geom_surfacevel[belt_geom_id, motion_axis] = direction_sign * speed
            # This optimization flag is set at compile time. Keep it valid
            # when starting a belt that was compiled with zero velocity.
            model.flg_surfacevel = bool(np.any(model.geom_surfacevel))

    def update_belt_visuals() -> None:
        if not belt_slats_mocap_ids:
            return
        length = float(args.conveyor_length)
        motion_min = (args.conveyor_x if motion_axis == 0 else args.conveyor_y) - length / 2.0
        speed = conveyor_state["speed"]
        count = len(belt_slats_mocap_ids)
        pitch = length / max(1, count)
        travel = float(conveyor_state["travel"])
        for i, mocap_id in enumerate(belt_slats_mocap_ids):
            motion_coord = motion_min + ((i * pitch + travel) % length)
            pos = np.array(
                [args.conveyor_x, args.conveyor_y, args.conveyor_top_z + 0.0008],
                dtype=np.float64,
            )
            pos[motion_axis] = motion_coord
            data.mocap_pos[mocap_id] = pos

    control_hooks = []

    def step_sim() -> None:
        """Advance physics; belt friction transports the free pipe."""
        conveyor_state["travel"] += direction_sign * conveyor_state["speed"] * args.dt
        update_belt_visuals()
        for hook in control_hooks:
            hook()
        backend.step()
        if video_state["writer"] is not None:
            video_state["elapsed"] += args.dt
            if video_state["elapsed"] >= 1.0 / args.video_fps:
                video_state["elapsed"] %= 1.0 / args.video_fps
                capture_video_frame()
        update_camera_display()

    # The initial arm posture is specified directly in joint space, not inferred
    # from the pipe pose or from a Cartesian wrist offset. A7 Lite zero pose is
    # naturally hanging; rotating shoulder-pitch joint 1 toward +pi/2 (left) or
    # -pi/2 (right) swings the arm forward toward a horizontal ready posture.
    if len(arm_joint_names) != 7:
        raise RuntimeError(
            f"Expected 7 A7 Lite arm joints, got {len(arm_joint_names)}: {arm_joint_names}"
        )
    if args.start_arm_qpos is None:
        fixed_start_qpos = np.zeros(7, dtype=np.float64)
        fixed_start_qpos[0] = math.pi / 2.0 if args.arm_side == "left" else -math.pi / 2.0
    else:
        fixed_start_qpos = np.asarray(args.start_arm_qpos, dtype=np.float64)

    if fixed_start_qpos.shape != (7,):
        raise ValueError("--start-arm-qpos must contain exactly 7 joint angles")

    # Validate the fixed posture against the actual MJCF joint limits.
    for name, jid, q in zip(arm_joint_names, arm_mj_joint_ids, fixed_start_qpos):
        if jid < 0:
            raise KeyError(f"Arm joint {name!r} not found in MuJoCo model")
        if bool(model.jnt_limited[jid]):
            lo, hi = model.jnt_range[jid]
            if not (lo <= q <= hi):
                raise ValueError(
                    f"Initial angle for {name} is {q:.3f} rad, outside [{lo:.3f}, {hi:.3f}]"
                )

    # Put the arm in the fixed joint-space posture before deriving the default
    # wrist orientation. This makes the visible initial posture horizontal and
    # independent of where the pipe is placed.
    data.qpos[arm_qpos_adr] = fixed_start_qpos
    data.qvel[arm_dof_adr] = 0.0
    mujoco.mj_forward(model, data)
    initial_wrist = robot.ee_pose_b(hand_frame)[0].detach().cpu().numpy()
    if args.wrist_quat is None and args.grasp_orientation in {"mouth", "along-conveyor"}:
        # Preserve the axial mouth-insertion orientation. Candidate rolls
        # orient the four fingers through the hollow pipe while the thumb stays
        # outside its wall.
        if args.grasp_orientation == "mouth":
            insertion_unit = -mouth_unit
            yaw_deg = math.degrees(math.atan2(insertion_unit[1], insertion_unit[0]))
            yaw_deg = (yaw_deg + 180.0) % 360.0 - 180.0
        else:
            yaw_deg = 0.0
            if motion_axis == 1:
                yaw_deg = -90.0 if args.arm_side == "left" else 90.0
        yaw = math.radians(yaw_deg)
        relative_quat = (
            math.cos(0.5 * yaw),
            0.0,
            0.0,
            math.sin(0.5 * yaw),
        )
        root_quat_world = tuple(float(v) for v in data.xquat[root_body_id])
        initial_quat_world = _quat_mul(root_quat_world, initial_wrist[3:7])
        target_quat_world = _quat_mul(relative_quat, initial_quat_world)
        wrist_quat_root = tuple(
            float(v) for v in _world_to_root_quaternion(
                model, data, root_body_id, target_quat_world
            )
        )
        mode_label = "mouth-axis" if args.grasp_orientation == "mouth" else "along-conveyor"
        wrist_orientation_label = f"{mode_label} (world yaw {yaw_deg:+.0f} deg)"
    elif args.wrist_quat is None:
        wrist_quat_root = tuple(float(v) for v in initial_wrist[3:7])
        wrist_orientation_label = "initial"
    else:
        q_world = np.asarray(args.wrist_quat, dtype=np.float64)
        q_world /= np.linalg.norm(q_world) + 1e-12
        wrist_quat_root = tuple(
            float(v) for v in _world_to_root_quaternion(model, data, root_body_id, q_world)
        )
        wrist_orientation_label = "explicit --wrist-quat"

    print(
        "[grasp] fixed initial arm qpos (rad): "
        + ", ".join(f"{name}={q:.3f}" for name, q in zip(arm_joint_names, fixed_start_qpos)),
        flush=True,
    )
    print(
        f"[grasp] initial wrist pose (root): {_fmt(initial_wrist)}",
        flush=True,
    )
    print(f"[grasp] target wrist orientation: {wrist_orientation_label}", flush=True)


    def set_arm_target(target) -> None:
        target_t = torch.as_tensor(target, dtype=torch.float32).reshape(1, -1)
        robot.set_joint_position_target(target_t, joint_ids=arm_ids)

    def solve_world_waypoint(
        goal_world, target_quat_root=None, ik_restarts=None, ik_max_iters=None
    ):
        goal_root = np.asarray(
            _world_to_root_position(model, data, root_body_id, goal_world), dtype=np.float64
        )
        q_goal, pos_residual, rot_residual = _solve_arm_ik_qpos(
            mujoco,
            model,
            data,
            robot,
            arm_role=arm_role,
            hand_frame=hand_frame,
            joint_names=arm_joint_names,
            target_pos_root=goal_root,
            target_quat_root=(
                wrist_quat_root if target_quat_root is None else target_quat_root
            ),
            damping=args.arm_damping,
            max_iters=args.ik_max_iters if ik_max_iters is None else ik_max_iters,
            restarts=args.ik_restarts if ik_restarts is None else ik_restarts,
            pos_tol=args.ik_pos_tol,
            rot_tol=args.ik_rot_tol,
        )
        return q_goal, goal_root, pos_residual, rot_residual

    def set_arm_qpos_direct(q_target) -> None:
        q_target = np.asarray(q_target, dtype=np.float64)
        data.qpos[arm_qpos_adr] = q_target
        data.qvel[arm_dof_adr] = 0.0
        backend._apply_mimic_snap()
        mujoco.mj_forward(model, data)
        set_arm_target(q_target)

    def update_palm_target_marker(position_world, quat_root) -> None:
        """Move the visual palm-frame triad to a proposed grasp pose."""
        root_quat_world = tuple(float(v) for v in data.xquat[root_body_id])
        quat_world = _quat_mul(root_quat_world, quat_root)
        data.mocap_pos[palm_marker_mocap_id] = np.asarray(position_world, dtype=np.float64)
        data.mocap_quat[palm_marker_mocap_id] = np.asarray(quat_world, dtype=np.float64)
        mujoco.mj_forward(model, data)

    def drive_arm_to_world(
        viewer,
        goal_world,
        duration_s: float,
        hand_feedback_step=None,
        stop_on_pipe_contact: bool = False,
        target_quat_root=None,
    ) -> bool:
        q_start = data.qpos[arm_qpos_adr].copy()
        q_goal, goal_root, pos_residual, rot_residual = solve_world_waypoint(
            goal_world, target_quat_root=target_quat_root
        )
        print(
            f"[grasp] IK waypoint solution: position={pos_residual * 1000:.1f} mm, "
            f"orientation={math.degrees(rot_residual):.1f} deg",
            flush=True,
        )
        n = max(2, int(duration_s / control_dt))
        pipe_contact_stop = False

        def pipe_contact_summary() -> tuple[set[str], bool, str]:
            descriptions = []
            contacting_fingers = set()
            blocking_contact = False
            seen = set()
            for contact_index in range(data.ncon):
                contact = data.contact[contact_index]
                geom1, geom2 = int(contact.geom1), int(contact.geom2)
                if geom1 in pipe_geom_ids:
                    hand_geom = geom2
                    pipe_geom = geom1
                elif geom2 in pipe_geom_ids:
                    hand_geom = geom1
                    pipe_geom = geom2
                else:
                    continue
                body_id = int(model.geom_bodyid[hand_geom])
                if body_id not in hand_body_ids:
                    continue
                body_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, body_id
                ) or f"body#{body_id}"
                finger_name = finger_body_to_group.get(body_id, "palm/other")
                if finger_name == "palm/other":
                    blocking_contact = True
                else:
                    contacting_fingers.add(finger_name)
                    if "distal" not in body_name.lower() and "tip" not in body_name.lower():
                        blocking_contact = True
                pipe_geom_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_GEOM, pipe_geom
                ) or f"geom#{pipe_geom}"
                key = (finger_name, body_name, pipe_geom_name)
                if key in seen:
                    continue
                seen.add(key)
                descriptions.append(f"{finger_name}:{body_name} vs {pipe_geom_name}")
            description = "; ".join(descriptions[:6]) or "contact body not identified"
            return contacting_fingers, blocking_contact, description

        ignored_tip_contact_reported = False
        for i in range(n):
            alpha = (i + 1) / n
            q_cmd = (1.0 - alpha) * q_start + alpha * q_goal
            set_arm_target(q_cmd)
            for _ in range(args.decimation):
                step_sim()
                if hand_feedback_step is not None:
                    hand_feedback_step()
                if stop_on_pipe_contact and _count_hand_object_contacts(
                    mujoco, model, data, hand_body_ids, pipe_geom_ids
                ) > 0:
                    contacting_fingers, blocking_contact, contact_description = (
                        pipe_contact_summary()
                    )
                    if blocking_contact:
                        pipe_contact_stop = True
                        break
                    if contacting_fingers and not ignored_tip_contact_reported:
                        print(
                            "[grasp] distal fingertip contact; continuing only "
                            f"to the planned insertion pose ({contact_description})",
                            flush=True,
                        )
                        ignored_tip_contact_reported = True
            if pipe_contact_stop:
                # Cancel the remaining Cartesian interpolation at the first
                # hand-to-pipe collision and hold the measured joint pose.
                set_arm_target(data.qpos[arm_qpos_adr].copy())
                print(
                    "[grasp] palm/proximal or multi-finger pipe contact detected; "
                    "stopping arm descent at current pose",
                    flush=True,
                )
                print(
                    f"[grasp] insertion-stop contact parts: {pipe_contact_summary()[2]}",
                    flush=True,
                )
                break
            if viewer is not None:
                viewer.sync()
            if not args.no_realtime:
                time.sleep(control_dt)

        # Transit waypoints settle briefly, but an insertion waypoint must
        # not keep applying force to the free pipe after reaching its target.
        # Freeze at the measured pose once the bounded insertion is complete.
        if stop_on_pipe_contact and not pipe_contact_stop:
            set_arm_target(data.qpos[arm_qpos_adr].copy())
        elif not pipe_contact_stop:
            set_arm_target(q_goal)
            for _ in range(max(1, int(0.25 / control_dt))):
                for _ in range(args.decimation):
                    step_sim()
                    if hand_feedback_step is not None:
                        hand_feedback_step()
                if viewer is not None:
                    viewer.sync()
                if not args.no_realtime:
                    time.sleep(control_dt)

        actual = robot.ee_pose_b(hand_frame)[0, :3].detach().cpu().numpy()
        err = float(np.linalg.norm(actual - goal_root))
        if pipe_contact_stop:
            print(
                f"[grasp] contact stop left {err * 1000:.1f} mm to the proposed palm target",
                flush=True,
            )
        else:
            print(f"[grasp] wrist tracking error: {err * 1000:.1f} mm", flush=True)
        return pipe_contact_stop

    def _sample_pipe_position_for_attempt() -> np.ndarray:
        position = np.asarray(object_pos, dtype=np.float64).copy()
        mode = args.pipe_orientation
        if mode == "mixed":
            mode = "horizontal" if pipe_placement_state["round"] % 2 == 0 else "upright"
        pipe_placement_state.update(orientation=mode, round=pipe_placement_state["round"] + 1)
        args.trial_pipe_orientation = mode
        args.trial_pipe_yaw_deg = (float(pipe_placement_rng.uniform(*args.object_yaw_range_deg))
                                  if args.object_yaw_range_deg is not None else args.pipe_yaw_deg)
        belt_label = "moving belt" if args.conveyor_speed > 0 else "stopped belt"
        pose_label = "SIM POSE DIAGNOSTIC" if args.pose_source == "simulation" else "RGB-D reach"
        video_state["round_label"] = f"Round {pipe_placement_state['round']} | yaw {args.trial_pipe_yaw_deg:.1f} | {belt_label} | {pose_label}"
        if args.object_model == "dn110mm-U009":
            from conveyor_dn110 import resting_position
            position = resting_position(position, args.trial_pipe_yaw_deg, args.conveyor_top_z)
        elif mode == "upright":
            position[2] = args.conveyor_top_z + args.pipe_length / 2
        if args.randomize_pipe_position:
            # Failed attempts reobserve the same freely moving body.
            lateral, axial = args.pipe_position_jitter
            # Sample uniformly from the intersection, never clamp sampled points
            # onto a rail or spawn a partially unsupported pipe off the deck.
            # Project the finite cylinder onto each deck coordinate, including
            # the annular rim thickness, for arbitrary horizontal yaw.
            extent = np.full(3, args.pipe_diameter / 2)
            if args.object_model == "dn110mm-U009":
                from conveyor_dn110 import resting_bounds
                bounds = resting_bounds(args.trial_pipe_yaw_deg)
                extent = np.max(np.abs(bounds), axis=0)
            elif mode == "horizontal":
                extent = (np.abs(pipe_axis) * (args.pipe_length + args.pipe_wall_thickness) / 2
                          + args.pipe_diameter / 2 * np.sqrt(np.maximum(0., 1 - pipe_axis**2)))
            for coordinate, jitter, half_extent, object_extent in (
                (1 - motion_axis, lateral, args.conveyor_width / 2, extent[1 - motion_axis]),
                (motion_axis, axial, args.conveyor_length / 2, extent[motion_axis]),
            ):
                deck_center = (args.conveyor_x, args.conveyor_y)[coordinate]
                low = max(position[coordinate] - jitter, deck_center - half_extent + object_extent + .01)
                high = min(position[coordinate] + jitter, deck_center + half_extent - object_extent - .01)
                if low > high:
                    raise ValueError("Requested pipe placement range does not intersect the supported deck")
                position[coordinate] = float(pipe_placement_rng.uniform(low, high))
        args.trial_object_position = position.tolist()
        return position

    def generate_pipe_grasp_candidates(object_center: np.ndarray):
        """Generate reachable poses for inserting four fingers through the mouth."""
        root_quat_world = tuple(float(v) for v in data.xquat[root_body_id])
        base_quat_world = _quat_mul(root_quat_world, wrist_quat_root)
        # Keep the four fingers centered while passing the rim. Apply the
        # thumb-side radial bias only after the fingers reach the planned
        # shallow axial insertion depth.
        roll_candidates = (20.0, 40.0)
        wall_bias = float(args.palm_wall_offset)
        radial_offset = thumb_out_unit * wall_bias
        candidates = []
        rejected_ik = 0
        ik_failure_examples = []
        rejected_approach_collision = 0
        print(
            "[grasp] screening RGB-D palm candidates with IK; arm stays at its start pose until one passes; "
            "four fingers enter the bore, thumb stays outside",
            flush=True,
        )
        # Keep the wrist farther outside the rim so the fingers only enter
        # shallowly and the thumb retains room to oppose them during closure.
        for gap_index, rim_gap in enumerate((0.070, 0.080, 0.090)):
            axial_offset = mouth_unit * (float(args.pipe_length) / 2.0 + rim_gap)
            for roll_deg in roll_candidates:
                half_angle = math.radians(roll_deg) * 0.5
                twist_world = (
                    math.cos(half_angle),
                    *(mouth_unit * math.sin(half_angle)),
                )
                candidate_quat_world = _quat_mul(twist_world, base_quat_world)
                candidate_quat_root = tuple(
                    float(v) for v in _world_to_root_quaternion(
                        model, data, root_body_id, candidate_quat_world
                    )
                )
                target_world = (
                    np.asarray(object_center, dtype=np.float64)
                    + axial_offset
                    + radial_offset
                )
                insert_world = (
                    np.asarray(object_center, dtype=np.float64) + axial_offset
                )
                try:
                    q_goal, _, pos_error, rot_error = solve_world_waypoint(
                        target_world,
                        target_quat_root=candidate_quat_root,
                        ik_restarts=args.ik_restarts,
                        ik_max_iters=args.ik_max_iters,
                    )
                    q_insert, _, insert_pos_error, insert_rot_error = solve_world_waypoint(
                        insert_world,
                        target_quat_root=candidate_quat_root,
                        ik_restarts=args.ik_restarts,
                        ik_max_iters=args.ik_max_iters,
                    )
                    pregrasp_world = insert_world + mouth_unit * max(
                        args.approach_height, 0.30
                    )
                    q_pregrasp, _, pre_pos_error, pre_rot_error = solve_world_waypoint(
                        pregrasp_world,
                        target_quat_root=candidate_quat_root,
                        ik_restarts=args.ik_restarts,
                        ik_max_iters=args.ik_max_iters,
                    )
                except RuntimeError as exc:
                    rejected_ik += 1
                    if len(ik_failure_examples) < 3:
                        ik_failure_examples.append(str(exc))
                    continue
                # Reject candidates whose open-hand joint-space approach
                # already intersects the pipe. IK reachability alone is
                # not enough for a safe grasp proposal.
                saved_qpos = data.qpos.copy()
                saved_qvel = data.qvel.copy()
                path_clear = True
                q_start = data.qpos[arm_qpos_adr].copy()
                for path_step in range(1, 13):
                    alpha = path_step / 12.0
                    data.qpos[arm_qpos_adr] = (
                        (1.0 - alpha) * q_start + alpha * q_pregrasp
                    )
                    backend._apply_mimic_snap()
                    mujoco.mj_forward(model, data)
                    if _count_hand_object_contacts(
                        mujoco, model, data, hand_body_ids, pipe_geom_ids
                    ) > 0:
                        path_clear = False
                        break
                data.qpos[:] = saved_qpos
                data.qvel[:] = saved_qvel
                backend._apply_mimic_snap()
                mujoco.mj_forward(model, data)
                if not path_clear:
                    rejected_approach_collision += 1
                    continue

                # Screen the centered axial insertion separately from the
                # intentional radial move toward the wall. The axial phase
                # must stay clear; contact during the final radial phase is
                # expected and is retained as candidate metadata.
                first_insertion_contact = None
                for path_step in range(1, 13):
                    alpha = path_step / 12.0
                    data.qpos[arm_qpos_adr] = (
                        (1.0 - alpha) * q_pregrasp + alpha * q_insert
                    )
                    backend._apply_mimic_snap()
                    mujoco.mj_forward(model, data)
                    if _count_hand_object_contacts(
                        mujoco, model, data, hand_body_ids, pipe_geom_ids
                    ) > 0:
                        first_insertion_contact = alpha
                        break
                first_radial_contact = None
                for path_step in range(1, 13):
                    alpha = path_step / 12.0
                    data.qpos[arm_qpos_adr] = (
                        (1.0 - alpha) * q_insert + alpha * q_goal
                    )
                    backend._apply_mimic_snap()
                    mujoco.mj_forward(model, data)
                    if _count_hand_object_contacts(
                        mujoco, model, data, hand_body_ids, pipe_geom_ids
                    ) > 0:
                        first_radial_contact = alpha
                        break
                data.qpos[:] = saved_qpos
                data.qvel[:] = saved_qvel
                backend._apply_mimic_snap()
                mujoco.mj_forward(model, data)

                travel = float(np.linalg.norm(q_pregrasp - q_start))
                # Favor clear axial insertion; radial wall contact is an
                # intentional part of this grasp and does not reject a pose.
                insertion_contact_penalty = (
                    0.08 * (1.0 - first_insertion_contact)
                    if first_insertion_contact is not None
                    else 0.0
                )
                score = (
                    pos_error + insert_pos_error + pre_pos_error
                    + 0.08 * (rot_error + insert_rot_error + pre_rot_error)
                    + 0.002 * travel
                    + insertion_contact_penalty
                )
                candidates.append({
                    "id": (gap_index, int(roll_deg)),
                    "world": target_world,
                    "insert_world": insert_world,
                    "pregrasp_world": pregrasp_world,
                    "quat_root": candidate_quat_root,
                    "rim_gap": rim_gap,
                    "wall_bias": wall_bias,
                    "first_insertion_contact": first_insertion_contact,
                    "first_radial_contact": first_radial_contact,
                    "insertion_contact_penalty": insertion_contact_penalty,
                    "roll_deg": roll_deg,
                    "pos_error": pos_error,
                    "rot_error": rot_error,
                    "insert_pos_error": insert_pos_error,
                    "insert_rot_error": insert_rot_error,
                    "pregrasp_q": q_pregrasp,
                    "score": score,
                })
        candidates.sort(key=lambda item: item["score"])
        print(
            f"[grasp] RGB-D generated {len(candidates)} collision-screened palm-pose candidates:",
            flush=True,
        )
        if not candidates:
            print(
                f"[grasp] candidate rejects: IK={rejected_ik}, "
                f"approach collision={rejected_approach_collision}",
                flush=True,
            )
            for failure in ik_failure_examples:
                print(f"[grasp] IK rejection detail: {failure}", flush=True)
        for rank, item in enumerate(candidates, start=1):
            contact_fraction = item["first_insertion_contact"]
            contact_label = (
                "none" if contact_fraction is None else f"{contact_fraction:.0%}"
            )
            print(
                f"[grasp]   #{rank:02d} id={item['id']} "
                f"palm_world={_fmt(item['world'])} m "
                f"quat_root={_fmt(item['quat_root'])} "
                f"pregrasp_world={_fmt(item['pregrasp_world'])} m "
                f"roll={item['roll_deg']:+.0f} deg gap={item['rim_gap']:.3f} m "
                f"radial_offset={item['wall_bias'] * 1000:.0f} mm "
                f"axial_contact={contact_label} "
                f"radial_contact={item['first_radial_contact'] if item['first_radial_contact'] is not None else 'none'} "
                f"score={item['score']:.5f}",
                flush=True,
            )
        if candidates:
            candidate_path = args.video_output.with_name(
                f"{args.video_output.stem}_candidates.json"
            )
            candidate_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_path.write_text(
                json.dumps(
                    {
                        "pipe_center_world": np.asarray(object_center).tolist(),
                        "mouth_outward_world": mouth_unit.tolist(),
                        "candidates": [
                            {
                                "rank": rank,
                                "id": list(item["id"]),
                                "palm_position_world_m": item["world"].tolist(),
                                "axial_insert_position_world_m": item["insert_world"].tolist(),
                                "palm_quaternion_root_wxyz": list(item["quat_root"]),
                                "pregrasp_position_world_m": item["pregrasp_world"].tolist(),
                                "rim_gap_m": item["rim_gap"],
                                "thumb_side_wall_bias_m": item["wall_bias"],
                                "first_insertion_contact_fraction": item["first_insertion_contact"],
                                "first_radial_contact_fraction": item["first_radial_contact"],
                                "roll_deg": item["roll_deg"],
                                "ik_position_error_m": item["pos_error"],
                                "ik_rotation_error_rad": item["rot_error"],
                                "score": item["score"],
                            }
                            for rank, item in enumerate(candidates, start=1)
                        ],
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            print(f"[grasp] saved candidate poses: {candidate_path.resolve()}", flush=True)
        return candidates

    def reset_scene(viewer=None, pipe_world_pos=None) -> None:
        restore = library_runtime.pop("restore", None)
        if restore is not None:
            restore()
        library_runtime.clear()
        control_hooks.clear()
        backend.reset()
        pipe_world_pos = np.asarray(
            object_pos if pipe_world_pos is None else pipe_world_pos,
            dtype=np.float64,
        )
        # Move the free pipe before activating its static weld. Updating the
        # weld's world-relative pose makes each sampled trial start in place
        # instead of being pulled back to the MJCF's original coordinates.
        data.qpos[object_free_qpos_adr:object_free_qpos_adr + 3] = pipe_world_pos
        if args.object_model == "dn110mm-U009":
            from conveyor_dn110 import resting_orientation
            data.qpos[object_free_qpos_adr + 3:object_free_qpos_adr + 7] = resting_orientation(
                getattr(args, "trial_pipe_yaw_deg", args.pipe_yaw_deg))[0]
        if pipe_placement_state["orientation"] == "upright":
            data.qpos[object_free_qpos_adr + 3:object_free_qpos_adr + 7] = [1., 0., 0., 0.]
        pipe_quat = data.qpos[object_free_qpos_adr + 3:object_free_qpos_adr + 7].copy()
        model.eq_data[pipe_anchor_eq_id, 3:10] = np.concatenate((pipe_world_pos, pipe_quat))
        data.eq_active[pipe_anchor_eq_id] = 1
        set_conveyor_speed(0.0)  # Keep the object stationary until G starts a trial.
        conveyor_state["travel"] = 0.0
        data.qvel[object_free_dof_adr:object_free_dof_adr + 6] = 0.0
        robot.write_gains(hand_role, args.hand_kp, args.hand_kd)
        set_hand_target(open_target)
        mujoco.mj_forward(model, data)
        update_belt_visuals()
        # Always restore the same fixed arm posture, regardless of pipe position.
        set_arm_qpos_direct(fixed_start_qpos)
        if args.grasp_library is None:
            preview_target = pipe_world_pos + mouth_unit * (
                float(args.pipe_length) / 2.0 + 0.030
            )
            update_palm_target_marker(preview_target, wrist_quat_root)
        else:
            # No simulator-derived target marker before a valid RGB-D plan.
            data.mocap_pos[palm_marker_mocap_id] = [0., 0., -10.]
        print("[grasp] arm reset to fixed start posture; conveyor stopped", flush=True)
        if viewer is not None:
            viewer.sync()

    def prepare_same_scene_retry(viewer=None) -> None:
        """Reopen the hand and recover locally without resetting the arm."""
        set_conveyor_speed(0.0)
        data.eq_active[pipe_anchor_eq_id] = 0
        mujoco.mj_forward(model, data)
        pipe_world_pos = data.xpos[object_body_id].copy()
        pipe_world_quat = data.xquat[object_body_id].copy()
        model.eq_data[pipe_anchor_eq_id, 3:10] = np.concatenate(
            (pipe_world_pos, pipe_world_quat)
        )
        data.eq_active[pipe_anchor_eq_id] = 1
        data.qvel[object_free_dof_adr:object_free_dof_adr + 6] = 0.0
        set_hand_target(open_target)
        # Let the fingers open under their normal actuators while the arm
        # remains exactly where the previous candidate left it.
        open_steps = max(1, int(math.ceil(0.35 / control_dt)))
        for _ in range(open_steps):
            for _ in range(args.decimation):
                step_sim()
            if viewer is not None:
                viewer.sync()
            if not args.no_realtime:
                time.sleep(control_dt)

        # If the previous attempt ended with the hand touching the pipe,
        # back away in short mouth-normal increments. This is a local recovery
        # from the measured end pose, never a trip back to the home posture.
        if _count_hand_object_contacts(mujoco, model, data, hand_body_ids, pipe_geom_ids) > 0:
            wrist_root = robot.ee_pose_b(hand_frame)[0, :3].detach().cpu().numpy()
            root_quat = data.xquat[root_body_id].copy()
            wrist_world = data.xpos[root_body_id] + _quat_rotate(root_quat, wrist_root)
            for retreat_cm in range(1, 9):
                retreat_goal = wrist_world + mouth_unit * (0.01 * retreat_cm)
                drive_arm_to_world(
                    viewer, retreat_goal, max(0.15, args.approach_duration * 0.25),
                    target_quat_root=wrist_quat_root,
                )
                if _count_hand_object_contacts(
                    mujoco, model, data, hand_body_ids, pipe_geom_ids
                ) == 0:
                    break
        mujoco.mj_forward(model, data)
        arm_pose = data.qpos[arm_qpos_adr].copy()
        print(
            f"[conveyor] retry starts from current arm pose "
            f"({_fmt(arm_pose)}); pipe remains at "
            f"{_fmt(data.xpos[object_body_id])} m in this sim",
            flush=True,
        )
        if viewer is not None:
            viewer.sync()

    def close_hand_direct(viewer):
        """Close quickly and allow a short, force-limited squeeze after contact."""
        sim_control_dt = args.dt * args.decimation
        q_command = np.clip(data.qpos[hand_qpos_adr].copy(), lower_np, upper_np)
        closure_start = q_command.copy()
        max_steps = max(1, int(math.ceil(args.hand_close_timeout / sim_control_dt)))
        max_joint_step = args.hand_close_speed * sim_control_dt
        contact_counts = {finger: 0 for finger in finger_joint_groups}
        finger_targets = close_target.copy()
        contact_overtravel_applied: set[str] = set()
        set_hand_target(q_command)
        print(
            "[grasp] fast force-limited closure; after stable contact each finger continues "
            f"{args.contact_overtravel_fraction:.0%} additional travel, then holds; "
            f">{args.hand_contact_force_threshold:.2f} N after "
            f"{args.contact_stop_fraction:.0%} travel",
            flush=True,
        )

        for _ in range(max_steps):
            for finger, indices in finger_joint_groups.items():
                q_command[indices] += np.clip(
                    finger_targets[indices] - q_command[indices],
                    -max_joint_step,
                    max_joint_step,
                )
            set_hand_target(q_command)
            for _ in range(args.decimation):
                step_sim()

            forces = _contacting_finger_forces(
                mujoco, model, data, pipe_geom_ids, finger_body_to_group
            )
            for finger, indices in finger_joint_groups.items():
                if finger in contact_overtravel_applied:
                    continue
                closing_range = np.abs(close_target[indices] - closure_start[indices])
                moved = np.abs(q_command[indices] - closure_start[indices])
                progress = float(np.mean(
                    np.divide(
                        moved,
                        closing_range,
                        out=np.ones_like(moved),
                        where=closing_range > 1e-6,
                    )
                ))
                eligible_for_contact_stop = progress >= args.contact_stop_fraction
                if (
                    eligible_for_contact_stop
                    and forces.get(finger, 0.0) >= args.hand_contact_force_threshold
                ):
                    contact_counts[finger] += 1
                else:
                    contact_counts[finger] = 0
                # Require two consecutive frames, then keep closing by a small
                # configured amount. This gives the finger time to seat around
                # the rim while the actuator torque cap limits the squeeze.
                if contact_counts[finger] >= 2:
                    contact_pose = q_command[indices].copy()
                    remaining = close_target[indices] - contact_pose
                    extra = np.minimum(
                        np.abs(remaining),
                        np.abs(close_target[indices] - closure_start[indices])
                        * args.contact_overtravel_fraction,
                    )
                    finger_targets[indices] = contact_pose + np.sign(remaining) * extra
                    contact_overtravel_applied.add(finger)

            set_hand_target(q_command)
            active_indices = [
                index
                for _, indices in finger_joint_groups.items()
                if not np.allclose(q_command[indices], finger_targets[indices], atol=1e-3)
                for index in indices
            ]
            if not active_indices:
                break
            viewer.sync()
            if not args.no_realtime:
                time.sleep(control_dt)

        print(
            "[grasp] fingers given post-contact overtravel: "
            + (", ".join(sorted(contact_overtravel_applied)) if contact_overtravel_applied else "none"),
            flush=True,
        )

        hand_hold_target = data.qpos[hand_qpos_adr].copy()
        set_hand_target(hand_hold_target)
        hold_steps = max(1, int(math.ceil(args.hand_contact_hold_time / sim_control_dt)))
        for _ in range(hold_steps):
            for _ in range(args.decimation):
                step_sim()
            viewer.sync()
            if not args.no_realtime:
                time.sleep(control_dt)

        final_forces = _contacting_finger_forces(
            mujoco, model, data, pipe_geom_ids, finger_body_to_group
        )
        contacted_fingers = {
            finger for finger, force in final_forces.items()
            if force >= args.hand_contact_force_threshold
        }
        other_fingers = contacted_fingers.intersection({"index", "middle", "ring", "pinky"})
        enough_contacts = "thumb" in contacted_fingers and bool(other_fingers)
        print(
            "[grasp] direct close contacts: "
            + (", ".join(sorted(contacted_fingers)) if contacted_fingers else "none"),
            flush=True,
        )
        print(f"[grasp] ready_for_lift={enough_contacts}", flush=True)

        def hold_closed():
            set_hand_target(hand_hold_target)

        return enough_contacts, hand_hold_target, contacted_fingers, hold_closed

    def run_grasp_attempt(
        viewer, attempt_index: int, trial_pipe_pos, used_candidate_ids: set
    ):
        if attempt_index == 0:
            reset_scene(viewer, trial_pipe_pos)
        else:
            prepare_same_scene_retry(viewer)
        if attempt_index == 0 and args.randomize_pipe_position:
            print(f"[conveyor] randomized pipe placement: {_fmt(trial_pipe_pos)} m", flush=True)
        # By default the pipe is a free body carried by the conveyor during
        # approach. --static-pipe is a diagnostic override; --keep-belt-running
        # additionally leaves the conveyor on during hand closure.
        moving_object = args.moving_object or args.keep_belt_running
        data.eq_active[pipe_anchor_eq_id] = 0 if moving_object else 1
        set_conveyor_speed(args.conveyor_speed if moving_object else 0.0)
        mujoco.mj_forward(model, data)

        object_start_world = estimate_object_world_from_camera()
        state_source = "head RGB/Depth camera"
        print(f"[conveyor] object state source: {state_source}", flush=True)

        candidates = generate_pipe_grasp_candidates(object_start_world)
        candidate = next(
            (item for item in candidates if item["id"] not in used_candidate_ids),
            None,
        )
        if candidate is None:
            raise RuntimeError("no unused reachable RGB-D pipe grasp candidates remain")
        update_palm_target_marker(candidate["world"], candidate["quat_root"])
        if viewer is not None:
            viewer.sync()
        print(
            f"[grasp] visual palm target updated: position={_fmt(candidate['world'])} m, "
            f"quat_root={_fmt(candidate['quat_root'])}",
            flush=True,
        )
        grasp_wrist_world = candidate["world"]
        print(
            f"[grasp] candidate {attempt_index + 1}: mouth gap={candidate['rim_gap']:.3f} m, "
            f"hand roll={candidate['roll_deg']:+.0f} deg, "
            f"IK residual={candidate['pos_error'] * 1000:.1f} mm / "
            f"{math.degrees(candidate['rot_error']):.1f} deg; "
            f"ranked {len(candidates)} RGB-D candidates",
            flush=True,
        )
        mouth_pregrasp_world = candidate["pregrasp_world"]

        grasp_mode = (
            "moving-belt" if moving_object and args.conveyor_speed > 0.0 else
            "free-pipe" if moving_object else "static-pipe"
        )
        print(f"\n[conveyor] Starting {grasp_mode} grasp", flush=True)
        print(f"[conveyor] workstation: {args.robot}; arm: {arm_role}; hand frame: {hand_frame}", flush=True)
        print(f"[conveyor] belt: center=({_fmt((args.conveyor_x, args.conveyor_y, args.conveyor_top_z))}), "
              f"size=({args.conveyor_length:.2f} x {args.conveyor_width:.2f} m), "
              f"direction={args.conveyor_direction}, speed={args.conveyor_speed:.3f} m/s", flush=True)
        print(f"[conveyor] initial pipe center: {_fmt(object_start_world)} m", flush=True)
        print(f"[conveyor] pipe pose estimate: {_fmt(object_start_world)} m", flush=True)
        print(f"[conveyor] pipe mouth normal: {_fmt(mouth_unit)}; thumb-out direction: "
              f"{_fmt(thumb_out_unit)}", flush=True)
        print(f"[conveyor] pipe-mouth rim grasp wrist target: {_fmt(grasp_wrist_world)} m", flush=True)
        transport_mode = (
            "anchored pipe" if not moving_object else
            "free pipe on stationary belt" if args.conveyor_speed <= 0.0 else
            "MuJoCo geom.surfacevel"
        )
        print(f"[conveyor] transport mode: {transport_mode}", flush=True)

        print("[conveyor] 1/6: align outside the mouth on the pipe axis", flush=True)
        drive_arm_to_world(
            viewer, mouth_pregrasp_world, args.approach_duration,
            target_quat_root=candidate["quat_root"],
        )
        actual_after_approach = estimate_object_world_from_camera()

        axial_insert_world = actual_after_approach + (
            candidate["insert_world"] - object_start_world
        )
        lift_world = grasp_wrist_world.copy()
        print(f"[conveyor] pipe after approach: {_fmt(actual_after_approach)} m", flush=True)
        print("[conveyor] 2/6: insert four fingers axially at the centered palm pose", flush=True)
        stopped_during_axial_insert = drive_arm_to_world(
            viewer,
            axial_insert_world,
            args.descent_duration if moving_object else args.approach_duration,
            stop_on_pipe_contact=True,
            target_quat_root=candidate["quat_root"],
        )
        if stopped_during_axial_insert:
            actual_wrist_root = robot.ee_pose_b(hand_frame)[0, :3].detach().cpu().numpy()
            root_quat = data.xquat[root_body_id].copy()
            grasp_wrist_world = data.xpos[root_body_id] + _quat_rotate(root_quat, actual_wrist_root)
            print(
                f"[conveyor] axial insertion limited by contact at: {_fmt(grasp_wrist_world)} m",
                flush=True,
            )
        else:
            actual_pipe_before_radial = estimate_object_world_from_camera()
            radial_target_world = actual_pipe_before_radial + (
                candidate["world"] - object_start_world
            )
            print("[conveyor] 3/6: shift radially toward the thumb-side wall after insertion", flush=True)
            stopped_during_radial_shift = drive_arm_to_world(
                viewer,
                radial_target_world,
                max(0.40, args.descent_duration * 0.5),
                stop_on_pipe_contact=True,
                target_quat_root=candidate["quat_root"],
            )
            if stopped_during_radial_shift:
                actual_wrist_root = robot.ee_pose_b(hand_frame)[0, :3].detach().cpu().numpy()
                root_quat = data.xquat[root_body_id].copy()
                grasp_wrist_world = data.xpos[root_body_id] + _quat_rotate(root_quat, actual_wrist_root)
                print(
                    f"[conveyor] radial shift limited by wall contact at: {_fmt(grasp_wrist_world)} m",
                    flush=True,
                )
            else:
                grasp_wrist_world = radial_target_world
        stopped_at_wall = stopped_during_axial_insert or (
            not stopped_during_axial_insert and stopped_during_radial_shift
        )

        if not args.keep_belt_running:
            if moving_object:
                print(
                    "[conveyor] pausing belt for hand closure; pipe remains a free rigid body",
                    flush=True,
                )
            set_conveyor_speed(0.0)
            data.qvel[object_free_dof_adr:object_free_dof_adr + 3] = 0.0
            mujoco.mj_forward(model, data)
            # Re-detect the pipe after insertion and compensate any visual
            # localization or belt-motion error before closing the fingers.
            actual_object = estimate_object_world_from_camera()
            actual_grasp_wrist = actual_object + (candidate["world"] - object_start_world)
            correction = float(np.linalg.norm(actual_grasp_wrist - grasp_wrist_world))
            print(f"[conveyor] actual pipe at grasp: {_fmt(actual_object)} m; "
                  f"intercept residual={correction * 1000:.1f} mm", flush=True)
            if correction > 0.003 and not stopped_at_wall:
                print("[conveyor] applying final wrist alignment correction", flush=True)
                drive_arm_to_world(
                    viewer, actual_grasp_wrist, 0.40,
                    target_quat_root=candidate["quat_root"],
                )
            if not stopped_at_wall:
                grasp_wrist_world = actual_grasp_wrist
            lift_world = grasp_wrist_world.copy()
            lift_world[2] += args.lift_height
        else:
            print("[conveyor] WARNING: belt remains running during direct closure; "
                  "the pipe may move away from the insertion target", flush=True)

        print("[conveyor] 4/6: close the four fingers against the pipe interior", flush=True)
        (
            grasp_ready,
            hand_hold_target,
            contacted_fingers,
            hand_feedback_step,
        ) = close_hand_direct(viewer)
        if not grasp_ready:
            print(
                "[conveyor] LIFT SKIPPED: requires thumb contact plus at least "
                "one of index/middle/ring/pinky. Check camera visibility, "
                "waypoint timing, wrist offset, or pipe placement.",
                flush=True,
            )
            return False, contacted_fingers, candidate["id"]

        print("[conveyor] 5/6: lift vertically", flush=True)
        set_hand_target(hand_hold_target)
        data.eq_active[pipe_anchor_eq_id] = 0
        mujoco.mj_forward(model, data)
        drive_arm_to_world(
            viewer, lift_world, args.lift_duration,
            hand_feedback_step=hand_feedback_step,
            target_quat_root=candidate["quat_root"],
        )

        print("[conveyor] 6/6: adaptive compliant hold and verify", flush=True)
        for _ in range(max(1, int(0.6 / control_dt))):
            for _ in range(args.decimation):
                step_sim()
                hand_feedback_step()
            viewer.sync()
            if not args.no_realtime:
                time.sleep(control_dt)

        object_z = float(data.xpos[object_body_id][2])
        contacts = _count_hand_object_contacts(mujoco, model, data, hand_body_ids, pipe_geom_ids)
        final_finger_forces = _contacting_finger_forces(
            mujoco, model, data, pipe_geom_ids, finger_body_to_group
        )
        lifted = object_z > object_start_world[2] + 0.04
        post_lift_fingers = {
            finger for finger, force in final_finger_forces.items()
            if force >= args.hand_contact_force_threshold
        }
        post_lift_other_fingers = post_lift_fingers.intersection(
            {"index", "middle", "ring", "pinky"}
        )
        post_lift_grasp_contact = (
            "thumb" in post_lift_fingers and len(post_lift_other_fingers) >= 1
        )
        print(
            f"[conveyor] pipe z={object_z:.3f} m; initial z={object_start_world[2]:.3f} m; "
            f"hand-pipe contacts={contacts}; lifted={lifted}; "
            f"finger_contacts={sorted(post_lift_fingers)}; "
            f"thumb_plus_one_other={post_lift_grasp_contact}",
            flush=True,
        )
        if lifted and post_lift_grasp_contact:
            print(
                "[conveyor] SUCCESS: pipe is lifted with thumb + at least one "
                "other finger still in contact.",
                flush=True,
            )
            return True, post_lift_fingers, candidate["id"]
        else:
            print(
                "[conveyor] NOT VERIFIED. Require >4 cm object lift and current "
                "thumb + at least one other-finger contact after lifting.",
                flush=True,
            )
            return False, post_lift_fingers, candidate["id"]

    def run_grasp(viewer) -> None:
        """Retry distinct RGB-D-ranked poses on the same pipe in the same sim."""
        trial_pipe_pos = _sample_pipe_position_for_attempt()
        used_candidate_ids = set()
        for attempt_index in range(args.max_grasp_attempts):
            print(
                f"[conveyor] closed-loop attempt {attempt_index + 1}/"
                f"{args.max_grasp_attempts}; same pipe={_fmt(trial_pipe_pos)} m",
                flush=True,
            )
            start_video_recording()
            try:
                success, observed_contacts, candidate_id = run_grasp_attempt(
                    viewer, attempt_index, trial_pipe_pos, used_candidate_ids
                )
            except RuntimeError as exc:
                if "no unused reachable RGB-D pipe grasp candidates remain" not in str(exc):
                    raise
                print("[conveyor] all collision-screened grasp candidates have been tried", flush=True)
                break
            if success:
                print(f"[conveyor] closed-loop grasp succeeded on attempt {attempt_index + 1}", flush=True)
                break
            used_candidate_ids.add(candidate_id)
            if attempt_index + 1 < args.max_grasp_attempts:
                print(
                    f"[conveyor] candidate {candidate_id} failed "
                    f"(contacts={sorted(observed_contacts)}); reopening and selecting "
                    "the next RGB-D-ranked palm pose on the same pipe",
                    flush=True,
                )
        else:
            print(
                f"[conveyor] no verified grasp after {args.max_grasp_attempts} attempts; "
                "increase --max-grasp-attempts or inspect the recorded video",
                flush=True,
            )

    def run_grasp_safe(viewer) -> None:
        """Record repeated trials; randomize and retry after each result."""
        start_video_recording()
        if args.grasp_library is not None:
            from conveyor_library_grasp import verify_library_grasps
            cycle = 0
            successes = 0
            rounds = []
            limit = args.grasp_cycles
            base_report = Path(args.validation_output)
            try:
                while limit == 0 or cycle < limit:
                    if not args.headless and not viewer.is_running():
                        return False
                    cycle += 1
                    if limit != 1:
                        args.validation_output = base_report.with_name(
                            f"{base_report.stem}_cycle_{cycle:04d}{base_report.suffix or '.json'}"
                        )
                    print(f"[conveyor] grasp cycle {cycle}; teleport pipe to a fresh random position "
                          "and reset arm/hand to the start pose", flush=True)
                    round_start = video_state["frames"] / args.video_fps
                    verified = verify_library_grasps(
                        args=args, model=model, data=data, backend=backend, robot=robot,
                        viewer=viewer, capture=capture_camera_frames, camera_id=camera_id,
                        reset=reset_scene, sample_position=_sample_pipe_position_for_attempt,
                        step=step_sim, set_arm_target=set_arm_target, solve=solve_world_waypoint,
                        control_hooks=control_hooks,
                        release_hand_pd=lambda: robot.set_joint_effort(
                            torch.zeros_like(hand_ids, dtype=torch.float32), joint_ids=hand_ids),
                        library_runtime=library_runtime,
                        set_conveyor_speed=set_conveyor_speed,
                        cancel_requested=lambda: (not args.headless and (not viewer.is_running()
                            or flags["reset"] or flags["open"])),
                        marker=update_palm_target_marker, record_start=start_video_recording,
                        video_state=video_state,
                        arm_joints=arm_mj_joint_ids, hand_joints=hand_mj_joint_ids,
                        hand_body=hand_body_id, root_body=root_body_id, pipe_body=object_body_id,
                        pipe_joint=object_freejoint_id, pipe_anchor=pipe_anchor_eq_id,
                        pipe_geoms=pipe_geom_ids, finger_map=finger_body_to_group,
                    )
                    rounds.append({"round": cycle, "success": bool(verified),
                                   "orientation": args.trial_pipe_orientation,
                                   "spawn_yaw_deg": args.trial_pipe_yaw_deg,
                                   "spawn_position_world_m": args.trial_object_position,
                                   "report": str(args.validation_output),
                                   "video_start_s": round_start,
                                   "video_end_s": video_state["frames"] / args.video_fps})
                    if not verified:
                        print(f"[conveyor] cycle {cycle} did not verify; its report is saved", flush=True)
                        if args.headless:
                            if limit == 0 or cycle < limit:
                                print("[conveyor] randomizing the pipe and trying a fresh cycle", flush=True)
                            continue
                        return False
                    successes += 1
                    print(f"[conveyor] cycle {cycle} succeeded (successful rounds: {successes})", flush=True)
                    # The next verification teleports the pipe and resets the
                    # arm/hand; it does not lower or physically put down the
                    # successfully lifted pipe. Retries within a round keep their pipe.
                print(f"[conveyor] finished {cycle} rounds: {successes} verified, "
                      f"{cycle - successes} failed", flush=True)
                return successes > 0
            finally:
                args.validation_output = base_report
                if limit != 1:
                    base_report.parent.mkdir(parents=True, exist_ok=True)
                    base_report.write_text(json.dumps({
                        "video": str(video_state["path"]), "random_seed": args.random_seed,
                        "pose_source": args.pose_source, "object_model": args.object_model,
                        "yaw_range_deg": args.object_yaw_range_deg,
                        "position_jitter_m": list(args.pipe_position_jitter),
                        "orientation_mode": args.pipe_orientation, "rounds": rounds,
                        "verified_rounds": sum(item["success"] for item in rounds),
                        "completed_rounds": len(rounds),
                    }, indent=2) + "\n")
        try:
            run_grasp(viewer)
        except RuntimeError as exc:
            set_conveyor_speed(0.0)
            data.qvel[object_free_dof_adr:object_free_dof_adr + 3] = 0.0
            print(f"[conveyor] TRIAL ABORTED: {exc}", flush=True)
            print(
                "[conveyor] Check camera framing, object visibility, IK reach, "
                "or waypoint durations.",
                flush=True,
            )
            reset_scene(viewer)

    flags = {"run": not args.wait_for_key, "reset": False, "open": False}

    def on_key(keycode: int) -> None:
        if keycode in (ord("G"), ord("g")):
            flags["run"] = True
        elif keycode in (ord("R"), ord("r")):
            flags["reset"] = True
        elif keycode in (ord("O"), ord("o")):
            flags["open"] = True

    print(f"[conveyor] loaded {args.robot}; pipe={_fmt(object_pos)} m; "
          f"belt center={_fmt((args.conveyor_x, args.conveyor_y, args.conveyor_top_z))} m", flush=True)
    print(f"[grasp] hand open target: {_fmt(open_target)}", flush=True)
    if args.grasp_library is None:
        print(f"[grasp] hand close target (joint limits): {_fmt(close_target)}", flush=True)
    else:
        print("[grasp] saved-library mode: each selected palm candidate supplies its validated hand-close target",
              flush=True)
    print(
        "[grasp] hand control: rate-limited direct closing + "
        f"{args.hand_torque_limit:.2f} Nm actuator cap",
        flush=True,
    )
    if args.headless:
        print("[conveyor] recording without windows; Ctrl+C stops the run", flush=True)
    else:
        print("[conveyor] Viewer keys: G=run/restart, R=reset, O=open hand, close window=quit", flush=True)

    # Start from the fixed joint-space horizontal ready pose. It does not depend on pipe position.
    reset_scene()

    if args.headless:
        class _HeadlessViewer:
            @staticmethod
            def sync() -> None:
                pass

        try:
            update_camera_display(force=True)
            verified = run_grasp_safe(_HeadlessViewer())
        finally:
            finish_video_recording()
            camera_state["window"] = None
            camera_renderer.close()
            video_renderer.close()
            backend.close()
        if args.grasp_library is not None and not verified:
            raise SystemExit(2)
        return

    camera_window = None
    try:
        with mjv.launch_passive(model, data, key_callback=on_key) as viewer:
            viewer.opt.geomgroup[5] = 1
            try:
                camera_window = _CameraWindow(args.camera_width, args.camera_height)
                camera_state["window"] = camera_window
            except Exception as exc:
                print(
                    f"[camera] could not open independent RGB/Depth window: {exc}; "
                    "frames will still be saved to disk",
                    flush=True,
                )
            update_camera_display(force=True)
            try:
                viewer.cam.lookat[:] = np.array(
                    [args.conveyor_x, args.conveyor_y, args.conveyor_top_z + 0.38]
                )
                viewer.cam.distance = 2.30
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -24
            except Exception:
                pass

            if flags["run"]:
                flags["run"] = False
                run_grasp_safe(viewer)

            while viewer.is_running():
                if flags["reset"]:
                    flags["reset"] = False
                    reset_scene(viewer)
                    print("[conveyor] reset to fixed horizontal arm posture; belt stopped", flush=True)
                if flags["open"]:
                    flags["open"] = False
                    set_hand_target(open_target)
                    print("[grasp] hand opened", flush=True)
                if flags["run"]:
                    flags["run"] = False
                    run_grasp_safe(viewer)

                # Keep the current arm and hand actuator targets active while idle.
                for _ in range(args.decimation):
                    step_sim()
                viewer.sync()
                if not args.no_realtime:
                    time.sleep(control_dt)
    finally:
        finish_video_recording()
        camera_state["window"] = None
        if camera_window is not None:
            camera_window.close()
        camera_renderer.close()
        video_renderer.close()
        backend.close()


if __name__ == "__main__":
    _main()
