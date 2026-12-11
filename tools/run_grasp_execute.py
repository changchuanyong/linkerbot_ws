import sys
sys.path[:0] = ['tools', 'conveyor_grasp_bundle/scripts']
import cv2
import grasp_pipe as grasp

def save_imshow(title, image):
    if 'projected palm pose' in title:
        path = '/tmp/grasp_preview_palm.png'
    else:
        path = '/tmp/grasp_preview_detect.png'
    cv2.imwrite(path, image)
    print(f'[preview] saved {path}', flush=True)

cv2.imshow = save_imshow
cv2.waitKey = lambda delay: ord('q') if delay == 1 else -1

args = grasp.parse_args(['--execute', '--calibration', '/tmp/grasp-extrinsics-v1.json', '--settle-timeout', '8'])
print('[exec] calibration:', args.calibration, 'side:', args.side, 'can:', args.can, 'hand-can:', args.hand_can, 'settle:', args.settle_timeout, flush=True)
raise SystemExit(grasp.run(args))
