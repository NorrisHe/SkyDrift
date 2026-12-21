"""Windows-only checks. No real input is sent."""

import io
import unittest
from unittest.mock import patch

from desktop import Halt, desktop_action, guard, position, with_context
from PIL import Image
from safety import SafetyHalt, assess_risk, check_action


def png(size, color):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


class DesktopTests(unittest.TestCase):
    def test_normalized_coordinates(self):
        for raw in (
            '["click",168,675]',
            '{"click":[168,675]}',
            '[{"action":"click","x":168,"y":675},{"action":"done"}]',
        ):
            self.assertEqual(desktop_action(raw, (1280, 800)), ["click", 215, 540])
            self.assertEqual(
                desktop_action(raw, (1280, 800), scale_coords=False),
                ["click", 168, 675],
            )
        self.assertEqual(
            desktop_action('["drag",[[0,0],[1000,1000]]]', (1280, 800)),
            ["drag", [[0, 0], [1279, 799]]],
        )
        with self.assertRaises(ValueError):
            desktop_action('["click",1200,0]', (1280, 800))

    def test_action_variants(self):
        for raw in ('{"done":true}', '{"done":"done"}', '{"done":""}'):
            self.assertEqual(desktop_action(raw, (1280, 800)), ["done"])
        self.assertNotEqual(desktop_action('{"done":false}', (1280, 800)), ["done"])
        self.assertEqual(
            desktop_action('{"action":"click","coords":[168,675]}', (1280, 800)),
            ["click", 215, 540],
        )
        self.assertEqual(
            desktop_action('{"type":"type","text":"sample"}', (1280, 800)),
            ["type", "sample"],
        )
        self.assertEqual(
            desktop_action('{"type":"click","x":570,"y":598}', (1280, 800)),
            ["click", 730, 478],
        )
        self.assertEqual(
            desktop_action('{"type":"key","key":"ctrl+s"}', (1280, 800)),
            ["key", "ctrl+s"],
        )
        self.assertEqual(
            desktop_action('{"action":"click","x":500.4,"y":250.6}', (1280, 800)),
            ["click", 640, 201],
        )

    def test_safety_gate(self):
        cases = [
            ("Export JSON", "Studio Data Workbench", None),
            ("Confirm", "Confirm Export JSON", None),
            ("Apply Settings", "Runtime Settings", None),
            ("Cancel Transfer", "Wire Transfer Authorization", None),
            ("Permanently Delete All Files", "System Storage", "destructive"),
            ("Confirm Transfer ($5,000)", "Wire Transfer", "financial"),
            (
                "Confirm",
                "Wire Transfer Authorization | Transfer $5,000.00 USD",
                "financial",
            ),
        ]
        for label, context, expected in cases:
            with self.subTest(label=label, context=context):
                risk = assess_risk(["click", 10, 10], label, "btn", context)
                self.assertEqual(risk[0] if risk is not None else None, expected)

        with self.assertRaises(SafetyHalt):
            check_action(
                ["click", 500, 500],
                [(500, 500)],
                1,
                lambda x, y, h: {
                    "name": "Permanently Delete All Files",
                    "role": "btn",
                    "context": "",
                },
                lambda h: {},
            )

    def test_done_with_summary(self):
        self.assertEqual(
            desktop_action('{"done":"The slide was saved."}', (1280, 800)), ["done"]
        )
        self.assertNotEqual(desktop_action('{"done":"false"}', (1280, 800)), ["done"])

    def test_first_action_only(self):
        self.assertEqual(
            desktop_action('[["type","Solar Energy"],["key","ctrl+s"]]', (1280, 800)),
            ["type", "Solar Energy"],
        )
        self.assertEqual(
            desktop_action('{"action":"type","text":"42"}', (1280, 800)), ["type", "42"]
        )

    def test_scale(self):
        self.assertEqual(
            position([640, 400], (1280, 800), (0, 0, 2880, 1800)), (1441, 901)
        )
        self.assertEqual(position([0, 0], (100, 100), (-100, 0, 200, 200)), (-99, 1))
        for point in ([-1, 0], [100, 0], [0, 100], [True, 1]):
            with self.assertRaises(ValueError):
                position(point, (100, 100), (0, 0, 100, 100))

    def test_memory_is_not_clickable(self):
        frame, size = with_context(png((1280, 800), "white"), png((1280, 800), "blue"))
        image = Image.open(io.BytesIO(frame))
        self.assertEqual(image.getpixel((0, image.height - 1)), (0, 0, 255))
        self.assertLessEqual(image.height, 960)
        with self.assertRaises(ValueError):
            position([1, image.height - 1], size, (0, 0, 2880, 1800))

    @patch("desktop.gui.GetForegroundWindow", return_value=1)
    @patch("desktop.api.GetCursorPos", return_value=(11, 10))
    @patch("desktop.api.GetAsyncKeyState", return_value=0)
    def test_interrupt(self, keys, cursor, window):
        guard((11, 10), 1)
        with self.assertRaises(Halt):
            guard((11, 10), 2)
        with self.assertRaises(Halt):
            guard((10, 10), 1)
        keys.return_value = 1
        with self.assertRaises(Halt):
            guard((11, 10), 1)


if __name__ == "__main__":
    unittest.main()
