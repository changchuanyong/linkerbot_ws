import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hardware"))

import hw_check


def _fragments(code: bytes) -> list[tuple[int, bytes]]:
    return [
        (index, code[offset:offset + 6])
        for index, offset in enumerate(hw_check._SERIAL_OFFSETS)
        if offset < len(code)
    ]


class ProductCodeAssemblerTests(unittest.TestCase):
    def test_full_four_fragments(self):
        assembler = hw_check.ProductCodeAssembler()
        for marker, payload in _fragments(b"LHO6-04.2-533-L-B-1-E\x00"):
            assembler.add(marker, payload)
        self.assertTrue(assembler.complete)
        self.assertEqual(assembler.text(), "LHO6-04.2-533-L-B-1-E")

    def test_out_of_order_with_short_terminal(self):
        assembler = hw_check.ProductCodeAssembler()
        fragments = _fragments(b"LHO6-04.2-533-L")
        for marker, payload in reversed(fragments):
            assembler.add(marker, payload)
        self.assertTrue(assembler.complete)
        self.assertEqual(assembler.text(), "LHO6-04.2-533-L")

    def test_incomplete_without_terminal(self):
        assembler = hw_check.ProductCodeAssembler()
        assembler.add(0, b"LHO6-0")
        assembler.add(1, b"4.2-53")
        self.assertFalse(assembler.complete)
        with self.assertRaises(hw_check.ProtocolError):
            assembler.text()

    def test_missing_middle_fragment(self):
        assembler = hw_check.ProductCodeAssembler()
        assembler.add(0, b"LHO6-0")
        assembler.add(2, b"3-L\x00")
        self.assertFalse(assembler.complete)

    def test_conflicting_duplicate_rejected(self):
        assembler = hw_check.ProductCodeAssembler()
        assembler.add(0, b"LHO6-0")
        with self.assertRaises(hw_check.ProtocolError):
            assembler.add(0, b"LHO6-1")

    def test_byte_offset_markers(self):
        assembler = hw_check.ProductCodeAssembler()
        assembler.add(0, b"LHO6-0")
        assembler.add(6, b"4.2-53")
        assembler.add(12, b"3-L\x00")
        self.assertTrue(assembler.complete)
        self.assertEqual(assembler.text(), "LHO6-04.2-533-L")

    def test_invalid_marker_rejected(self):
        assembler = hw_check.ProductCodeAssembler()
        with self.assertRaises(hw_check.ProtocolError):
            assembler.add(4, b"abc")


class ParseProductCodeTests(unittest.TestCase):
    def test_left(self):
        info = hw_check.parse_product_code("LHO6-04.2-533-L-B-1-E")
        self.assertEqual(info["serial"], "533")
        self.assertEqual(info["side"], "left")
        self.assertEqual(info["model"], "O6")

    def test_right(self):
        info = hw_check.parse_product_code("LHO6-04.2-514-R-B-1-E")
        self.assertEqual(info["serial"], "514")
        self.assertEqual(info["side"], "right")

    def test_wrong_model(self):
        with self.assertRaises(hw_check.ProtocolError):
            hw_check.parse_product_code("LHL10-04.2-514-R-B-1-E")

    def test_unknown_side(self):
        with self.assertRaises(hw_check.ProtocolError):
            hw_check.parse_product_code("LHO6-04.2-514-X-B-1-E")

    def test_incomplete(self):
        with self.assertRaises(hw_check.ProtocolError):
            hw_check.parse_product_code("LHO6-04.2-514")


class ParseVersionTests(unittest.TestCase):
    def test_firmware(self):
        self.assertEqual(hw_check.parse_version(b"\xc2\x03\x03\x01"), "3.3.1")

    def test_wrong_length(self):
        self.assertIsNone(hw_check.parse_version(b"\xc2\x03\x03"))


def _result(interface, hands=(), motors=None, error=None):
    return {
        "interface": interface,
        "error": error,
        "hands": list(hands),
        "motors": dict(motors or {}),
    }


def _hand(side, serial):
    return {"side": side, "serial": serial, "model": "O6",
            "firmware": "3.3.1", "product_code": f"LHO6-04.2-{serial}-{side[0].upper()}"}


def _all_good_results():
    return [
        _result("can0", motors={i: "1b5601" for i in range(51, 58)}),
        _result("can1", motors={i: "1d5601" for i in range(61, 68)}),
        _result("can2", hands=[_hand("left", "533")]),
        _result("can3", hands=[_hand("right", "514")]),
    ]


class EvaluateTests(unittest.TestCase):
    def _failed(self, checks):
        return [c["label"] for c in checks if not c["ok"]]

    def test_all_good(self):
        checks = hw_check.evaluate(_all_good_results())
        self.assertEqual(self._failed(checks), [])
        self.assertEqual(len(checks), 6)

    def test_any_serial_accepted(self):
        results = _all_good_results()
        results[2]["hands"] = [_hand("left", "999")]
        self.assertEqual(self._failed(hw_check.evaluate(results)), [])

    def test_missing_motor(self):
        results = _all_good_results()
        del results[0]["motors"][53]
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("right 臂电机 51-57 全在线", failed)

    def test_missing_hand(self):
        results = _all_good_results()
        results[3]["hands"] = []
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("right 手检出唯一", failed)

    def test_duplicate_hand_role(self):
        results = _all_good_results()
        results[3]["hands"] = [_hand("left", "533")]
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("left 手检出唯一", failed)
        self.assertIn("right 手检出唯一", failed)

    def test_cross_side_motors_on_one_bus(self):
        results = _all_good_results()
        results[0]["motors"][61] = "1d5601"
        del results[1]["motors"][61]
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("can0 总线独立", failed)
        self.assertIn("left 臂检出唯一", failed)

    def test_hand_and_arm_on_one_bus(self):
        results = _all_good_results()
        results[0]["hands"] = [_hand("left", "533")]
        results[2]["hands"] = []
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("can0 总线独立", failed)

    def test_interface_error(self):
        results = _all_good_results()
        results[0] = _result("can0", error="OSError: bus off")
        failed = self._failed(hw_check.evaluate(results))
        self.assertIn("can0 接口可用", failed)
        self.assertIn("right 臂检出唯一", failed)


class BringUpTests(unittest.TestCase):
    def test_non_root_uses_sudo_and_sets_bitrate(self):
        with patch.object(hw_check.os, "geteuid", return_value=1000, create=True), patch.object(
            hw_check.subprocess, "run"
        ) as run:
            self.assertTrue(hw_check.bring_up("can2"))
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands, [
            ["sudo", "ip", "link", "set", "can2", "type", "can", "bitrate", "1000000"],
            ["sudo", "ip", "link", "set", "can2", "up"],
        ])

    def test_root_without_sudo(self):
        with patch.object(hw_check.os, "geteuid", return_value=0, create=True), patch.object(
            hw_check.subprocess, "run"
        ) as run:
            self.assertTrue(hw_check.bring_up("can0"))
        self.assertEqual(run.call_args_list[0].args[0][0], "ip")

    def test_failure_returns_false(self):
        error = subprocess.CalledProcessError(1, "ip", stderr="RTNETLINK: Operation not permitted")
        with patch.object(hw_check.os, "geteuid", return_value=1000, create=True), patch.object(
            hw_check.subprocess, "run", side_effect=error
        ):
            self.assertFalse(hw_check.bring_up("can2"))


if __name__ == "__main__":
    unittest.main()
