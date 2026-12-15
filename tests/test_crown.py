"""Regression cases for crown-root detection, tracing and drawing."""

import unittest

import cv2
import numpy as np

from plant_phenotype.root_phenotype.crown import detect_crown_roots
from plant_phenotype.root_phenotype.crown_trace import draw_crown_paths, trace_crown_roots


BASE = (100, 100, 30)


def _mask(*paths):
    mask = np.zeros((300, 300), np.uint8)
    for path in paths:
        cv2.polylines(mask, [np.array(path, np.int32)], False, 255, 3)
    return mask


def _shoot():
    rgb = np.zeros((300, 300, 3), np.uint8)
    cv2.rectangle(rgb, (91, 0), (109, 100), (75, 175, 35), -1)
    return rgb


class TestCrownRoots(unittest.TestCase):
    def test_automatic_base_ignores_segmented_shoot_in_any_orientation(self):
        rgb = _shoot()
        mask = _mask([(100, 100), (100, 210)], [(100, 100), (15, 190)], [(100, 100), (185, 190)])
        mask[:101, 91:110] = 255
        original = mask.copy()
        for turns, center in enumerate([(100, 100), (100, 199), (199, 199), (199, 100)]):
            with self.subTest(turns=turns):
                result = detect_crown_roots(np.rot90(mask, turns), np.rot90(rgb, turns))
                self.assertEqual(result.status, "ok")
                np.testing.assert_allclose(result.base[:2], center, atol=6)
                self.assertEqual(len(result.exits), 3)
                self.assertTrue(all(e.rings == 5 and not e.review for e in result.exits))
        np.testing.assert_array_equal(mask, original)

    def test_distal_fork_and_detached_fragment_do_not_add_origins(self):
        mask = _mask([(100, 100), (100, 210)], [(100, 165), (230, 210)], [(145, 80), (195, 80)])
        result = detect_crown_roots(mask > 0, base=BASE)
        self.assertEqual(len(result.exits), 1)
        np.testing.assert_allclose(result.exits[0].point, (100, 130), atol=2)
        self.assertFalse(result.exits[0].review)

    def test_tangent_does_not_create_two_roots(self):
        result = detect_crown_roots(_mask([(10, 130), (250, 130)]), base=BASE)
        self.assertEqual(result.exits, ())

    def test_three_visible_roots_across_scales(self):
        mask = _mask([(100, 100), (100, 210)], [(100, 100), (15, 190)], [(100, 100), (185, 190)])
        for scale in (0.5, 1, 2):
            with self.subTest(scale=scale):
                resized = cv2.resize(
                    mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST
                )
                result = detect_crown_roots(resized, base=np.array(BASE) * scale)
                self.assertEqual(len(result.candidates), 3)
                for exit_ in result.candidates:
                    x, y = exit_.point
                    self.assertTrue(resized[y, x])

    def test_one_entrance_with_two_early_branches_needs_review(self):
        mask = _mask([(100, 100), (100, 138), (45, 230)], [(100, 138), (155, 230)])
        result = detect_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.exits), 1)
        self.assertIn("bundle", result.exits[0].review)
        self.assertEqual(result.candidates, ())

    def test_near_crossing_flags_both_entrances(self):
        mask = _mask([(86, 110), (100, 151), (148, 215)], [(114, 110), (100, 151), (52, 215)])
        result = detect_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.exits), 2)
        self.assertTrue(all("bundle" in e.review for e in result.exits))

    def test_short_emergence_is_retained_but_specks_are_not(self):
        mask = _mask([(100, 100), (100, 147)], [(131, 100), (135, 100)])
        result = detect_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.exits), 1)
        self.assertEqual(result.exits[0].review, ("short",))

    def test_mask_gap_is_not_evidence_of_a_grain(self):
        result = detect_crown_roots(_mask([(100, 134), (100, 225)]), base=BASE)
        self.assertEqual(len(result.exits), 1)
        self.assertEqual(result.exits[0].review, ("gap",))

    def test_grain_edge_is_ambiguous_and_never_counted_twice(self):
        rgb = _shoot()
        cv2.ellipse(rgb, (100, 147), (26, 40), 0, 0, 360, (220, 140, 40), -1)
        for start in (100, 187):
            with self.subTest(start=start):
                mask = _mask([(100, start), (100, 280)])
                result = detect_crown_roots(mask, rgb, base=BASE)
                self.assertEqual(result.base, BASE)
                self.assertEqual(len(result.exits), 1)
                self.assertIn("grain", result.exits[0].review)
                self.assertGreaterEqual(result.exits[0].point[1], start)

    def test_white_reflection_in_mask_is_excluded(self):
        rgb = _shoot()
        cv2.line(rgb, (100, 100), (230, 100), (245, 245, 245), 15)
        mask = _mask([(100, 100), (230, 100)], [(100, 100), (100, 225)])
        result = detect_crown_roots(mask, rgb, base=BASE)
        self.assertEqual(len(result.exits), 1)
        self.assertEqual(result.exits[0].point[0], 100)

    def test_visible_root_across_grain_has_a_single_supported_exit(self):
        rgb = _shoot()
        cv2.ellipse(rgb, (100, 147), (26, 40), 0, 0, 360, (220, 140, 40), -1)
        cv2.line(rgb, (100, 100), (100, 280), (245, 218, 184), 3)
        mask = _mask([(100, 100), (100, 280)])
        result = detect_crown_roots(mask, rgb, base=BASE)
        self.assertEqual(len(result.exits), 1)
        self.assertEqual(result.candidates, result.exits)

    def test_missing_evidence_is_not_a_zero_count(self):
        self.assertEqual(detect_crown_roots(_mask(), _shoot()).status, "empty_mask")
        mask = _mask([(100, 100), (200, 200)])
        for rgb in (None, np.zeros((300, 300, 3), np.uint8)):
            result = detect_crown_roots(mask, rgb)
            self.assertEqual(result.status, "base_not_found")
            self.assertIsNone(result.base)
        self.assertEqual(detect_crown_roots(mask, base=(15, 15, 8)).status, "no_exits")

    def test_invalid_inputs(self):
        for mask, rgb, base in [
            (_shoot(), None, BASE),
            (np.array([[np.nan]]), None, None),
            (_mask(), _shoot()[:-1], BASE),
            (_mask(), _shoot().astype(float), BASE),
            (_mask(), None, (100, 100, 0)),
            (_mask(), None, (-1, 50, 10)),
            (_mask(), None, (50, 50, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                detect_crown_roots(mask, rgb, base=base)


class TestCrownTracing(unittest.TestCase):
    def assert_on_mask(self, mask, paths):
        for path in paths:
            points = np.asarray(path.points)
            x, y = points.T
            self.assertTrue(mask[y, x].all())
            self.assertTrue(np.all(np.abs(np.diff(points, axis=0)).max(axis=1) == 1))
            self.assertEqual(len(set(path.points)), len(path.points))
            self.assertGreater(
                np.linalg.norm(points[-1] - BASE[:2]), np.linalg.norm(points[0] - BASE[:2])
            )

    def test_crossing_pairs_opposite_arms_and_marks_shared_pixels(self):
        mask = _mask([(86, 110), (100, 151), (148, 215)], [(114, 110), (100, 151), (52, 215)])
        result = trace_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.paths), 2)
        self.assert_on_mask(mask, result.paths)
        left, right = result.paths
        self.assertGreater(left.points[0][0], 100)
        self.assertLess(right.points[0][0], 100)
        overlap = set(left.points) & set(right.points)
        self.assertTrue(overlap)
        for path in result.paths:
            self.assertEqual(overlap, {xy for a, b in path.shared for xy in path.points[a:b]})

    def test_shared_proximal_shaft_can_have_two_distinct_tips(self):
        mask = _mask([(100, 100), (100, 145), (45, 230)], [(100, 145), (155, 230)])
        result = trace_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.paths), 2)
        self.assert_on_mask(mask, result.paths)
        left, right = result.paths
        self.assertEqual(left.origin, right.origin)
        self.assertNotEqual(left.tip, right.tip)
        self.assertEqual(left.shared[0][0], 0)

    def test_sharp_side_branch_rejected(self):
        mask = _mask([(100, 100), (100, 210)], [(100, 165), (230, 210)])
        result = trace_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.paths), 1)
        np.testing.assert_allclose(result.paths[0].tip, (100, 210), atol=2)

    def test_no_bridge_to_a_detached_fragment(self):
        mask = _mask([(100, 100), (100, 175)], [(100, 190), (100, 290)])
        result = trace_crown_roots(mask, base=BASE)
        self.assertEqual(len(result.paths), 1)
        self.assert_on_mask(mask, result.paths)
        self.assertLess(result.paths[0].tip[1], 180)

    def test_occluded_shaft_starts_after_the_gap_without_claiming_an_origin(self):
        rgb = np.zeros((300, 300, 3), np.uint8)
        cv2.ellipse(rgb, (100, 135), (24, 32), 0, 0, 360, (220, 140, 40), -1)
        mask = _mask([(100, 157), (100, 190)], [(100, 202), (100, 285)])
        result = trace_crown_roots(mask, rgb, base=(100, 100, 24))
        self.assertEqual(len(result.paths), 1)
        path = result.paths[0]
        self.assertIsNone(path.origin)
        self.assertGreaterEqual(path.points[0][1], 200)
        self.assert_on_mask(mask, result.paths)

    def test_shoot_is_excluded_even_when_rotated(self):
        mask = _mask([(100, 100), (100, 210)], [(100, 100), (15, 190)], [(100, 100), (185, 190)])
        mask[:101, 91:110] = 255
        for turns in range(4):
            result = trace_crown_roots(np.rot90(mask, turns), np.rot90(_shoot(), turns))
            self.assertEqual(len(result.paths), 3)
            for path in result.paths:
                points = np.array(path.points)
                for _ in range(turns):
                    points = np.column_stack((299 - points[:, 1], points[:, 0]))
                self.assertGreater(points[-1, 1], 165)

    def test_overlay_preserves_input_and_draws_shared_span(self):
        mask = _mask([(100, 100), (100, 145), (45, 230)], [(100, 145), (155, 230)])
        result = trace_crown_roots(mask, base=BASE)
        rgb = _shoot()
        drawn = draw_crown_paths(rgb, result, width=2)
        np.testing.assert_array_equal(rgb, _shoot())
        self.assertTrue((drawn[137, 100] == 255).all())
        a, b = (drawn[p.tip[1], p.tip[0]] for p in result.paths)
        self.assertFalse(np.array_equal(a, b))
        with self.assertRaises(ValueError):
            draw_crown_paths(rgb, result, width=0)

    def test_no_base_or_no_mask_produces_no_lines(self):
        for mask in (_mask(), _mask([(100, 100), (100, 250)])):
            result = trace_crown_roots(mask)
            self.assertEqual(result.paths, ())
            np.testing.assert_array_equal(draw_crown_paths(_shoot(), result), _shoot())


if __name__ == "__main__":
    unittest.main()
