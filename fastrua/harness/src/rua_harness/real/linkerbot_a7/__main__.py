"""Entry point: re-exec under the ROS/Orbbec environment, then run the CLI."""
import os
import sys

from . import _workspace


def _run():
    root = _workspace.find_workspace_root()
    _workspace.ensure_tools(root)
    import grasp_camera

    # grasp_camera.prepare_environment re-execs `python *sys.argv`; rewrite argv
    # to the -m form so the re-exec keeps package context for relative imports.
    # Only when the re-exec will actually happen (first pass); on the second
    # pass the original argv must reach argparse untouched.
    if (os.environ.get('LINKERBOT_GRASP_ROS_READY') != '1'
            and sys.argv and sys.argv[0].endswith('__main__.py')):
        sys.argv = ['-m', 'rua_harness.real.linkerbot_a7', *sys.argv[1:]]
    grasp_camera.prepare_environment()
    from .session import main

    return main()


if __name__ == '__main__':
    sys.exit(_run())