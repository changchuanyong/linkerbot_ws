# %%
# Stage C perception dry-run (read-only). SAM3 service must be running.
# Place one DN110 pipe fitting on the table within the head camera's view.
robot.look()
masks = robot.find('over_shoulder', 'DN110 pipe fitting')
print('masks:', len(masks))
assert masks, 'SAM3 found no pipe fitting; check lighting/view or the text prompt'
robot.look(masks=masks)

# %%
thing = robot.measure(masks[0])
print('center', thing.center, 'top', thing.top, 'size', thing.size, 'grip_yaw', thing.grip_yaw)
# Operator: compare center/top against a physical ruler (+/- 1-2 cm) and check
# grip_yaw lies along the pipe axis. If out of tolerance, return to Stage A.
spot = robot.to_world('over_shoulder', tuple(masks[0].centroid))
print('mask-center back-projection', spot)
print('STAGE_C_PERCEPTION_OK — operator: sign off against ruler measurements')