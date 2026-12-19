"""Perception geometry and gravity-preserving transfer of the saved grasps."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("conveyor_library_grasp", ROOT / "scripts/conveyor_library_grasp.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def synthetic_library(close_fraction=.48):
    """Test-only horizontal cylinder, with local +Z pointing along world +X."""
    center = np.array([.25, -.1, .9])
    candidates = []
    for i in range(60):
        roll = (i % 24) * 15
        theta = np.deg2rad(roll)
        x, y, z = .08 * np.cos(theta), .08 * np.sin(theta), .05
        c, s = np.cos(theta / 2), np.sin(theta / 2)
        candidates.append({
            "candidate_id": str(i), "roll_deg": roll, "tilt_deg": (i // 24) * 5,
            "position_pipe_m": [x, y, z],
            "position_world_m": center + [z, y, -x],
            "quaternion_pipe_wxyz": [c, 0, 0, s],
            "quaternion_world_wxyz": np.array([c, s, c, s]) / np.sqrt(2),
        })
    return {"frames": {"reference_pipe_position_world_m": center},
            "control": {"close_fraction": close_fraction}, "candidates": candidates}


class ConveyorLibraryTests(unittest.TestCase):
    def saved_library(self, name):
        path = ROOT / "grasp_library" / name
        if not path.exists():
            self.skipTest(f"External cylinder grasp library missing: {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_visual_velocity_uses_rgbd_track_and_rejects_outlier(self):
        times = np.array([0., .12, .24, .36, .48])
        centers = np.column_stack((.31 + .002 * times, -.4 + .06 * times,
                                   np.full(5, .975)))
        centers[2, 1] += .025
        center, velocity, evidence = module.estimate_visual_motion(times, centers)
        np.testing.assert_allclose(velocity, [.002, .06, 0.], atol=.002)
        np.testing.assert_allclose(center, [.31096, -.3712, .975], atol=.002)
        self.assertEqual(evidence['source'], 'timestamped RGB-D centers only')
        self.assertEqual(evidence['inlier_frames'], 4)

    def test_visual_velocity_requires_several_visible_frames(self):
        with self.assertRaises(module.ObservationUnavailable):
            module.estimate_visual_motion([0., .1], [[0, 0, 0], [0, .01, 0]])

    def test_no_grasp_selection_before_visibility_and_no_swallowed_physics_error(self):
        clock, selections = [0.], []
        def observe():
            if clock[0] < 1.:
                raise module.ObservationUnavailable('not in view')
            return 'visible'
        result = module.wait_for_intercept(observe,
            lambda observation, event: selections.append(clock[0]) or observation,
            lambda dt: clock.__setitem__(0, clock[0] + dt), lambda: clock[0],
            2., .5, [], lambda: None)
        self.assertEqual(result, 'visible')
        self.assertEqual(selections, [1.])
        def unsafe_observe():
            raise module.PhysicalValidityError('unsafe contact')
        with self.assertRaises(module.PhysicalValidityError):
            module.wait_for_intercept(unsafe_observe, lambda *_: None, lambda _: None,
                                     lambda: 0., 2., .5, [], lambda: None)

    def test_upright_shell_recovers_center_and_orientation_from_partial_rgbd(self):
        center = np.array([.31, -.08, .95])
        theta, height = np.meshgrid(np.linspace(.15, 2.4, 50), np.linspace(-.045, .05, 20))
        outer = center + np.column_stack((.075 * np.cos(theta.ravel()),
                                         .075 * np.sin(theta.ravel()), height.ravel()))
        theta, radius = np.meshgrid(np.linspace(0, 2 * np.pi, 100), np.linspace(.069, .075, 5))
        rim = center + np.column_stack((radius.ravel() * np.cos(theta.ravel()),
                                       radius.ravel() * np.sin(theta.ravel()),
                                       np.full(theta.size, .05)))
        observed, axis, evidence = module.fit_pipe(np.vstack((outer, rim)), .075, .006, .1, .9, [0, 1, 0])
        self.assertEqual(evidence['orientation'], 'upright')
        np.testing.assert_allclose(observed, center, atol=.0005)
        np.testing.assert_allclose(axis, [0, 0, 1])

    def test_upright_transfer_samples_valid_frames_and_skips_bottom_mouth(self):
        self.check_upright(self.saved_library("pipe_od150_id138_length100_mass100g_o6_left_v2.json"))

    def test_synthetic_upright_transfer(self):
        self.check_upright(synthetic_library())

    def check_upright(self, library):
        center = np.array([.3, 0, .95])
        poses = list(module.library_world_poses(library, center, [0, 0, -1]))
        self.assertEqual(len(poses), len(library['candidates']) * 8)
        self.assertEqual(len({p['id'] for p in poses}), len(poses))
        self.assertEqual(list(module.library_world_poses(library, center, [0, 0, 1])), [])
        for pose in poses:
            np.testing.assert_allclose(pose['rotation'].T @ pose['rotation'], np.eye(3), atol=1e-10)
            self.assertAlmostEqual(np.linalg.det(pose['rotation']), 1.)
            np.testing.assert_allclose(pose['mouth_outward'], [0, 0, 1])

    def test_two_v6_libraries_keep_diverse_poses_and_candidate_specific_closure(self):
        paths = [ROOT / 'grasp_library/pipe_od150_id138_length100_mass100g_o6_left_v6.json',
                 ROOT / 'grasp_library/pipe_thumb_inside_lift100_close65_v6.json']
        self.check_diversity([(path, self.saved_library(path.name)) for path in paths])

    def test_synthetic_candidate_specific_closure(self):
        self.check_diversity([(Path("outside.json"), synthetic_library(.48)),
                              (Path("inside.json"), synthetic_library(.65))])

    def check_diversity(self, libraries):
        candidates = module.select_library_candidates(libraries, 48)
        self.assertEqual(len(candidates), 96)
        self.assertTrue(all(candidate['candidate_id'].startswith(path.stem + '/')
                            for candidate, (path, _) in zip(candidates[:48], [libraries[0]] * 48)))
        controls = {candidate['_runtime_control']['close_fraction'] for candidate in candidates}
        self.assertEqual(controls, {.48, .65})
        combined = dict(libraries[0][1], candidates=candidates)
        poses = list(module.library_world_poses(combined, np.array([.3, 0., .975]), [0, -1, 0]))
        self.assertEqual(len(poses), len(candidates))
        self.assertEqual({pose['control']['close_fraction'] for pose in poses}, {.48, .65})

    def test_online_shortlist_ranks_nearby_poses_and_preserves_each_library_family(self):
        def pose(identifier, x):
            return {"id": identifier, "nominal_position": np.array([x, 0., 0.]),
                    "mouth_outward": np.array([0., 0., 1.])}
        poses = [pose("family_a/a1", .8), pose("family_a/a2", .2),
                 pose("family_a/a3", .4), pose("family_b/b1", .6),
                 pose("family_b/b2", .1), pose("family_b/b3", .3)]
        chosen = module.prioritize_online_poses(poses, [0., 0., .08], 2)
        self.assertEqual(len(chosen), 4)
        self.assertEqual({item["id"].split("/")[0] for item in chosen}, {"family_a", "family_b"})
        distances = [np.linalg.norm(item["nominal_position"] + .08 * item["mouth_outward"]
                                    - np.array([0., 0., .08])) for item in chosen]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual({item["id"] for item in chosen},
                         {"family_a/a2", "family_a/a3", "family_b/b2", "family_b/b3"})

    def test_online_shortlist_preserves_both_mouths_within_each_family(self):
        poses = []
        for family in ('inside', 'outside'):
            for mouth in ('left', 'right'):
                for index in range(3):
                    poses.append({"id": f"{family}/{mouth}_{index}", "mouth_id": mouth,
                                  "nominal_position": np.array([float(index), 0., 0.]),
                                  "mouth_outward": np.array([0., 0., 1.])})
        chosen = module.prioritize_online_poses(poses, [0., 0., .08], 2)
        self.assertEqual(len(chosen), 8)
        self.assertEqual({pose['mouth_id'] for pose in chosen}, {'left', 'right'})
        self.assertEqual({pose['id'].split('/')[0] for pose in chosen}, {'inside', 'outside'})
        tried = {pose['id'] for pose in chosen[:4]}
        retried = module.prioritize_online_poses(poses, [0., 0., .08], 2, tried_ids=tried)
        self.assertTrue(all(pose['id'] not in tried for pose in retried[:4]))

    def test_online_shortlist_caps_candidates_per_family_and_mouth(self):
        poses = []
        for family in ('thumb_inside', 'four_inside'):
            for mouth in ('mouth_a', 'mouth_b'):
                for index in range(9):
                    poses.append({"id": f"{family}/candidate_{index}", "mouth_id": mouth,
                                  "nominal_position": np.array([float(index), 0., 0.]),
                                  "mouth_outward": np.array([0., 0., 1.])})
        chosen = module.prioritize_online_poses(poses, [0., 0., .08], 3)
        counts = {}
        for pose in chosen:
            group = (pose['id'].split('/')[0], pose['mouth_id'])
            counts[group] = counts.get(group, 0) + 1
        self.assertEqual(len(counts), 4)
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(len(chosen), 12)

    def test_approach_variants_put_untried_combinations_first(self):
        poses = [{'id': 'a'}, {'id': 'b'}]
        variants = module.approach_variants(poses, (.03, .015), {('a', .03)})
        self.assertEqual([(x['id'], x['pregrasp_distance_m']) for x in variants[:3]],
                         [('a', .015), ('b', .03), ('b', .015)])

    def test_schedule_starts_reach_before_object_reaches_intercept(self):
        slots = list(module.reach_schedule([0., -.65, .975], [0., .06, 0.],
                                          .55, .35, 4., .5))
        # A future grasp zone is identified from the CURRENT observation,
        # before advancing the simulation or waiting for current reachability.
        chosen = next(slot for slot in slots if slot['center_world_m'][1] >= -.40)
        self.assertAlmostEqual(chosen['reach_start_delay_s'], 3.)
        self.assertAlmostEqual(chosen['lead_time_s'], 4.2)
        at_departure = -.65 + .06 * chosen['reach_start_delay_s']
        self.assertLess(at_departure, chosen['center_world_m'][1])
        self.assertAlmostEqual(chosen['center_world_m'][1] - at_departure, .072)

    def test_schedule_predicts_negative_direction_and_immediate_reach(self):
        slots = list(module.reach_schedule([.65, 0., .975], [-.06, 0., 0.],
                                          .55, .35, 0., .5))
        self.assertEqual(len(slots), 1)
        self.assertEqual(slots[0]['reach_start_delay_s'], 0.)
        np.testing.assert_allclose(slots[0]['center_world_m'], [.578, 0., .975])

    def test_wait_reobserves_same_moving_object_before_selecting_intercept(self):
        clock = [0.]
        predictions, events = [], []
        def observe():
            return -.3 + .06 * clock[0]
        def select(center, event):
            prediction = center + .06 * 1.2
            predictions.append(prediction)
            return prediction if prediction >= -.18 else None
        result = module.wait_for_intercept(
            observe, select, lambda dt: clock.__setitem__(0, clock[0] + dt),
            lambda: clock[0], 3., .5, events, lambda: None)
        self.assertEqual(clock[0], 1.)
        self.assertAlmostEqual(result, -.168)
        self.assertEqual(len(predictions), 3)
        self.assertTrue(events[-1]['selected'])

    def test_unreachable_intercept_wait_is_bounded(self):
        clock = [0.]
        events = []
        with self.assertRaisesRegex(RuntimeError, 'Timed out'):
            module.wait_for_intercept(
                lambda: None, lambda observation, event: None,
                lambda dt: clock.__setitem__(0, clock[0] + dt),
                lambda: clock[0], 1.2, .5, events, lambda: None)
        self.assertAlmostEqual(clock[0], 1.2)

    def test_collision_sample_timing_matches_execution_smoothstep(self):
        for phase in np.linspace(0., 1., 21):
            time = module.path_phase_time(phase, .55)
            fraction = time / .55
            self.assertAlmostEqual(fraction * fraction * (3 - 2 * fraction), phase)

    def test_square_pixel_backprojection(self):
        rgb = np.zeros((240, 320, 3), dtype=np.uint8)
        depth = np.full((240, 320), 2.)
        rgb[120, 160] = [240, 242, 247]
        rgb[120, 180] = [240, 242, 247]
        rgb[120, 190] = [200, 0, 0]  # Old red pipe color is no longer selected.
        points = module.rgbd_points(rgb, depth, 42, np.zeros(3), np.eye(3))
        f = 120 / np.tan(np.deg2rad(21))
        np.testing.assert_allclose(points[0], [1 / f, -1 / f, -2])
        np.testing.assert_allclose(points[1], [41 / f, -1 / f, -2])

    def test_partial_cylinder_fit_recovers_translation_and_yaw(self):
        center = np.array([.34, -.02, .975])
        yaw = np.pi / 2 + .07
        axis = np.array([np.cos(yaw), np.sin(yaw), 0])
        lateral = np.cross([0., 0., 1.], axis)
        length, theta = np.meshgrid(np.linspace(-.05, .05, 24), np.linspace(.2, 1.8, 38))
        points = (center + length.ravel()[:, None] * axis
                  + .075 * np.cos(theta.ravel())[:, None] * lateral
                  + .075 * np.sin(theta.ravel())[:, None] * np.array([0, 0, 1]))
        observed, observed_axis, _ = module.fit_horizontal_pipe(points, .075, .006, .1, .9, [0, 1, 0])
        np.testing.assert_allclose(observed, center, atol=.0005)
        np.testing.assert_allclose(observed_axis, axis, atol=.005)
        _, _, evidence = module.fit_pipe(points, .075, .006, .1, .9, [0, 1, 0])
        self.assertEqual(evidence['orientation'], 'horizontal')

    def test_transverse_pipe_fit_does_not_assume_belt_aligned_axis(self):
        center = np.array([.36, -.2, .975])
        axial, theta = np.meshgrid(np.linspace(-.05, .05, 24), np.linspace(.2, 1.8, 38))
        for yaw in (0., .25, np.pi / 4):
            axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
            lateral = np.cross([0., 0., 1.], axis)
            points = (center + axial.ravel()[:, None] * axis
                      + .075 * np.cos(theta.ravel())[:, None] * lateral
                      + .075 * np.sin(theta.ravel())[:, None] * np.array([0, 0, 1]))
            observed, fitted_axis, evidence = module.fit_pipe(points, .075, .006, .1, .9, [0, 1, 0])
            self.assertEqual(evidence['orientation'], 'horizontal')
            np.testing.assert_allclose(observed, center, atol=.0005)
            self.assertGreater(abs(np.dot(fitted_axis, axis)), .999)

    def test_object_symmetry_frame_preserves_reference_gravity(self):
        self.check_gravity(self.saved_library("pipe_od150_id138_length100_mass100g_o6_left_v2.json"))

    def test_synthetic_gravity_preservation(self):
        self.check_gravity(synthetic_library())

    def check_gravity(self, library):
        self.assertGreaterEqual(len(library["candidates"]), 16)
        center = np.array([.3, 0, .975])
        reference_center = np.array(library["frames"]["reference_pipe_position_world_m"])
        # Reference pipe +X becomes -Y by rotating around vertical, so palm
        # height relative to the pipe must remain unchanged at either mouth.
        rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        poses = list(module.library_world_poses(library, center, [0, -1, 0]))
        self.assertEqual(len(poses), len(library["candidates"]))
        for saved, transformed in zip(library["candidates"], poses):
            expected = center + rotation @ (saved["position_world_m"] - reference_center)
            np.testing.assert_allclose(transformed["position"], expected, atol=1e-10)
            expected_rotation = rotation @ module.quat_matrix(saved["quaternion_world_wxyz"])
            np.testing.assert_allclose(transformed["rotation"], expected_rotation, atol=1e-10)
            np.testing.assert_allclose(module.quat_matrix(module.quat(transformed["rotation"])),
                                       transformed["rotation"], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
