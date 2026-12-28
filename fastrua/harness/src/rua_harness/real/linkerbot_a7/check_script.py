# %%
# Stage A read-only calibration check. No motor is enabled by this script.
# The arm must already be at a visible, safe start pose above the table
# (operator-positioned; the hanging zero pose is out of view and below the floor).
s = robot.state()
print(s)
assert len(s.at) == 3 and len(s.angles) == 3
assert s.width_m >= 0 and s.step == 0
print(robot.task)
robot.look(grid=True)
assert robot.image('over_shoulder').shape == (360, 640, 3)
assert robot.depth('over_shoulder').shape == (360, 640)
print(robot.camera('over_shoulder'))

# %%
# Forward projection: the current TCP must land on the hand in the picture.
# Operator: verify the marked pixel sits on the grasp point (< 5-10 px).
tcp = robot.state().at
px = robot.to_pixel(tcp, 'over_shoulder')
print('TCP', tcp, '-> pixel', px)
assert px is not None, 'TCP projects outside the head view; adjust the start pose'
robot.look(marks=[('world', tuple(tcp), 'TCP')])

# %%
# Back-projection on the base plane z=0: operator compares x/y against a ruler
# from the base origin and checks the returned z against the measured table
# height when pointing at the tabletop (+/- 1 cm).
spot = robot.to_world('over_shoulder', (320, 300), z=0.0)
print('base-plane back-projection', spot)
table = robot.to_world('over_shoulder', (320, 300))
print('depth back-projection (tabletop if the pixel is on it)', table)

# %%
try:
    robot.goto(by=(0, 0, .001))
except NotExecuted:
    print('Read-only motion refused')
else:
    raise AssertionError('Read-only motion was not refused')
dry = robot.goto(by=(0, 0, .001), dry_run=True)
assert dry.dry_run and not dry.moved and dry.steps == 0
print('dry_run preflight verified:', dry)
print('STAGE_A_READ_ONLY_OK — operator: sign off, then set calibration_review.status=validated')