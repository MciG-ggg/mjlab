# SO-101 follower MJCF

This asset provides a real-mesh MJCF for the SO-101 follower used by the
tutorial task `Mjlab-PickCube-SO101`.

The kinematic tree, joint names, joint ranges, actuator limits, and servo gains
are adapted from the Apache-2.0
[`TheRobotStudio/SO-ARM100`](https://github.com/TheRobotStudio/SO-ARM100)
`Simulation/SO101` model.

Both visual and collision geoms use the bundled STL meshes by default. Visual
geoms are in group 2 with collisions disabled; named mesh collision geoms are in
group 3 and are used for training, evaluation, and play mode so the policy does
not see a primitive-collision approximation during training.
