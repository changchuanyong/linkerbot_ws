import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import can_identity


class CanIdentityTests(unittest.TestCase):
    def setUp(self):
        can_identity.clear_cache()

    def tearDown(self):
        can_identity.clear_cache()

    def test_identifies_arm_and_hand_by_probe_result(self):
        def arm_probe(interface, side, timeout):
            return (interface, side) == ("can7", "right")

        def hand_probe(interface, timeout):
            if interface == "can2":
                return [("left", "529", "O6")]
            return []

        with patch.object(can_identity, "_arm_probe", side_effect=arm_probe), patch.object(
            can_identity, "_hand_probe", side_effect=hand_probe
        ):
            result = can_identity.identify(("can7", "can2"))

        self.assertEqual(result["right_arm"].interface, "can7")
        self.assertEqual(result["left_hand"].interface, "can2")
        self.assertEqual(result["left_hand"].serial, "529")
        self.assertEqual(result["left_hand"].model, "O6")

    def test_duplicate_role_is_rejected(self):
        with patch.object(can_identity, "_arm_probe", return_value=True), patch.object(
            can_identity, "_hand_probe", return_value=[]
        ), self.assertRaises(can_identity.CanIdentityError):
            can_identity.identify(("can0", "can1"))

    def test_resolve_uses_logical_role_and_can_alias(self):
        target = can_identity.Target("left_arm", "can3")
        with patch.dict(os.environ, {"LINKERBOT_CAN_IDENTITY": "1"}), patch.object(
            can_identity, "identify", return_value={"left_arm": target}
        ):
            self.assertEqual(can_identity.resolve_arm("can0", "left"), "can3")

    def test_identity_can_be_disabled_for_offline_tests(self):
        with patch.dict(os.environ, {"LINKERBOT_CAN_IDENTITY": "0"}):
            self.assertEqual(can_identity.resolve_arm("fake-arm", "right"), "fake-arm")
            self.assertEqual(can_identity.resolve_hand("fake-hand", "left"), "fake-hand")

    def test_contradictory_role_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "不一致"):
            can_identity.resolve_arm("can_left_arm", "right")
        with self.assertRaisesRegex(ValueError, "不一致"):
            can_identity.resolve_hand("can_left_hand", "right")


if __name__ == "__main__":
    unittest.main()
