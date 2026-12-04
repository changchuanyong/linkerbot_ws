from setuptools import find_packages, setup

package_name = "pipe_sorting"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/pipe_sorting"]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", [
            "config/pipe_sorting.example.yaml", "config/grasp.example.json",
        ]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="linkerbot_ws",
    maintainer_email="maintainer@example.com",
    description="A7/O6 tabletop pipe grasping and fdpose bridge",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "pose_bridge = pipe_sorting.pose_bridge:main",
        "grasp = pipe_sorting.grasp:main",
    ]},
)
