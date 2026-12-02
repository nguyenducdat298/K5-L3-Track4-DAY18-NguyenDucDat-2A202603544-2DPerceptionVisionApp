import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scene_logic import compute_scene_decisions, parse_mixed_results


class SceneDecisionTests(unittest.TestCase):
    def test_parse_and_crowding_alert(self):
        raw = (
            "<ref>person</ref><box><0><500><100><800></box>"
            "<box><100><400><300><800></box>"
            "<box><300><400><450><800></box>"
            "<box><800><350><950><800></box>"
            "<ref>bus</ref><box><10><200><800><750></box>"
        )
        parsed = parse_mixed_results(raw, "person</c>bus")
        self.assertEqual(len(parsed), 5)
        px_items = [
            {"label": p["label"], "type": "box", "px_xyxy": [p["coords"][0], p["coords"][1], p["coords"][2], p["coords"][3]]}
            for p in parsed
        ]
        dec = compute_scene_decisions(px_items, 1000, 1000, alert_class="person", alert_threshold=4)
        self.assertEqual(dec["counts_by_class"], {"person": 4, "bus": 1})
        self.assertTrue(dec["alert_triggered"])

        dec_ok = compute_scene_decisions(px_items, 1000, 1000, alert_class="person", alert_threshold=5)
        self.assertFalse(dec_ok["alert_triggered"])


if __name__ == "__main__":
    unittest.main()
