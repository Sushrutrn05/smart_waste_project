import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

PAGES = [
    "RR Nagar Dashboard",
    "Bin Monitoring",
    "Overflow Prediction",
    "Route Optimization",
]


class WasteOpsStreamlitTests(unittest.TestCase):
    def test_every_workspace_page_renders(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception, str(app.exception))

        for page in PAGES:
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception, f"{page}: {app.exception}")

    def test_route_planner_builds_capacity_safe_vehicle_routes(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.radio[0].set_value("Route Optimization").run()
        self.assertFalse(app.exception, str(app.exception))

        optimize = next(button for button in app.button if button.label == "Optimize collection routes")
        optimize.click().run()
        self.assertFalse(app.exception, str(app.exception))

        workspace = app.session_state["wasteops"]
        self.assertTrue(workspace["routes"], "Expected the default fleet to receive a feasible route plan.")
        for route in workspace["routes"].values():
            self.assertTrue(route["bins"], "Empty vehicle routes must not be presented as schedules.")
            self.assertGreater(route["load_l"], 0)
            self.assertLessEqual(route["load_l"], route["capacity_l"])

    def test_workspace_starts_with_consistent_fleet_and_no_fake_history(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception, str(app.exception))
        workspace = app.session_state["wasteops"]
        self.assertEqual(workspace["events"], [])
        self.assertTrue(all(row["collected"] == 0 and row["requests"] == 0 for row in workspace["history"]))
        self.assertFalse(any(job["status"] == "Completed" for job in workspace["jobs"]))
        self.assertTrue(all(job["status"] == "Detected" and job["vehicle"] == "Unassigned" for job in workspace["jobs"]))
        self.assertTrue(all(vehicle["available"] for vehicle in workspace["vehicles"]))
        self.assertEqual(workspace["routes"], {})

    def test_route_dispatch_assigns_existing_detected_request(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        workspace = app.session_state["wasteops"]
        detected_job = next(job for job in workspace["jobs"] if job["status"] == "Detected")
        target_id = detected_job["bin_id"]
        target = next(row for row in workspace["bins"] if row["id"] == target_id)
        workspace["routes"] = {
            "TRK-01": {
                "bins": [target_id],
                "load_l": int(target["capacity_l"] * target["fill_pct"] / 100),
                "capacity_l": 1200,
                "distance_km": 0.0,
            }
        }
        workspace["route_order"] = ["TRK-01"]
        app.radio[0].set_value("Route Optimization").run()
        dispatch = next(button for button in app.button if button.label == "Assign bins to TRK-01 (create jobs)")
        dispatch.click().run()
        self.assertFalse(app.exception, str(app.exception))
        request = next(job for job in workspace["jobs"] if job["bin_id"] == target_id)
        self.assertEqual(request["status"], "Assigned")
        self.assertEqual(request["vehicle"], "TRK-01")
        self.assertFalse(next(row for row in workspace["vehicles"] if row["id"] == "TRK-01")["available"])

    def test_training_cycle_advances_telemetry_and_opens_jobs(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.exception, str(app.exception))
        before = app.session_state["wasteops"]
        previous_time = before["simulation_time"]
        previous_cycles = before["simulation_cycles"]
        previous_fills = {row["id"]: row["fill_pct"] for row in before["bins"]}
        advance = next(button for button in app.button if button.label == "Advance operations")
        advance.click().run()
        self.assertFalse(app.exception, str(app.exception))
        after = app.session_state["wasteops"]
        self.assertEqual(after["simulation_cycles"], previous_cycles + 1)
        self.assertNotEqual(after["simulation_time"], previous_time)
        self.assertTrue(all(row["fill_pct"] >= previous_fills[row["id"]] for row in after["bins"]))
        self.assertTrue(after["telemetry_history"])
        self.assertTrue(any(job["status"] == "Detected" for job in after["jobs"]))

    def test_route_optimizer_skips_bins_with_assigned_or_in_progress_jobs(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        workspace = app.session_state["wasteops"]
        active_job = workspace["jobs"][0]
        active_job["status"] = "Assigned"
        active_job["vehicle"] = "TRK-01"
        # Keep all 4 vehicles available so total capacity is feasible; this test verifies active-job exclusion.
        app.radio[0].set_value("Route Optimization").run()
        next(button for button in app.button if button.label == "Optimize collection routes").click().run()
        self.assertFalse(app.exception, str(app.exception))
        self.assertTrue(workspace["routes"])
        self.assertTrue(all(active_job["bin_id"] not in route["bins"] for route in workspace["routes"].values()))

    def test_fuzzy_priority_is_bounded_and_monotonic_for_fill(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
        self.assertFalse(app.exception, str(app.exception))
        from person3_fuzzy_logic import calculate_priority

        low = calculate_priority(20, 5, "Low")
        high = calculate_priority(90, 5, "Low")
        self.assertGreaterEqual(low, 0)
        self.assertLessEqual(high, 100)
        self.assertGreater(high, low)


if __name__ == "__main__":
    unittest.main()
