# %%
# Stage B micro-motion smoke test. Run with --allow-motion --manual-stop,
# hand near the hardware E-stop, >= 15 cm above the table, empty hand.
# The controller gates motion on allow_motion + validated calibration; a
# read-only session would raise NotExecuted on the first goto below.
s = robot.state()
print(s)
print(robot.task)
assert s.at[2] > 0.15, 'start >= 15 cm above the base plane (table height on site)'

# %%
# Tiny relative moves at 0.05 m/s; each must settle within tolerance.
for by in ((0, 0, .03), (0, 0, -.03), (.03, 0, 0), (-.03, 0, 0), (0, .03, 0), (0, -.03, 0)):
    move = robot.goto(by=by, speed=0.05)
    print(by, move)
    assert move.reached, f'micro-move {by} did not reach'

# %%
# Empty-hand open/close; holding must read False on a full close.
print(robot.gripper('open'))
g = robot.gripper('close')
print(g)
assert g.holding is False, 'empty hand should reach full flexion'
print(robot.gripper('open'))

# %%
# The guard must refuse a target below the tool-envelope floor.
try:
    robot.goto(xyz=(s.at[0], s.at[1], -0.05))
except NotExecuted as exc:
    print('guard refused below-floor target:', exc)
else:
    raise AssertionError('below-floor target was not refused')
print('STAGE_B_SMOKE_OK — operator: confirm no interference, then sign off')