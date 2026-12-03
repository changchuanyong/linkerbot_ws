from setuptools import find_packages, setup

package_name = "pipe_sorting"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/pipe_sorting"]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/pipe_sorting.example.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="linkerbot_ws",
    maintainer_email="maintainer@example.com",
    description="Read-only fdpose-to-A7 pose and IK bridge",
    license="Apache-2.0",
    entry_points={"console_scripts": ["pose_bridge = pipe_sorting.pose_bridge:main"]},
)
