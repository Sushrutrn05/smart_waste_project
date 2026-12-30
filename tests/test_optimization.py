import time
import unittest

from person4_optimization import solve_vrp


def _bins(n=8):
    # Clustered around RR Nagar depot; small demands so 4 vehicles feasible.
    base = [
        (12.9272, 77.5271, 120),
        (12.9155, 77.5190, 140),
        (12.9305, 77.5095, 110),
        (12.9185, 77.5055, 130),
        (12.9249, 77.5195, 100),
        (12.9235, 77.5130, 150),
        (12.9208, 77.5280, 125),
        (12.9310, 77.5200, 115),
        (12.9220, 77.5120, 135),
        (12.9170, 77.5230, 145),
        (12.9290, 77.5150, 105),
        (12.9210, 77.5080, 160),
    ]
    return [{"latitude": lat, "longitude": lon, "waste_volume": vol} for lat, lon, vol in base[:n]]


class RouteOptimizationTests(unittest.TestCase):
    def test_empty_input_returns_no_routes(self):
        self.assertEqual(solve_vrp([]), {})

    def test_invalid_vehicle_count_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_vrp([], num_vehicles=0)

    def test_invalid_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            solve_vrp([{"latitude": 200, "longitude": 77.3, "waste_volume": 10}])

    def test_demand_over_capacity_is_rejected(self):
        with self.assertRaises(ValueError):
            solve_vrp([{"latitude": 28.5, "longitude": 77.3, "waste_volume": 1200}], vehicle_capacity=1000)

    def test_heterogeneous_vehicle_capacities_are_respected(self):
        bins = [
            {"latitude": 28.5410, "longitude": 77.3950, "waste_volume": 800},
            {"latitude": 28.5290, "longitude": 77.3880, "waste_volume": 500},
        ]
        routes = solve_vrp(bins, num_vehicles=2, vehicle_capacity=[600, 1000])
        self.assertEqual(len(routes), 2)
        capacities = [600, 1000]
        for index, route in enumerate(routes.values()):
            self.assertLessEqual(route["total_load"], capacities[index])

    def test_heterogeneous_capacity_count_must_match_fleet(self):
        with self.assertRaisesRegex(ValueError, "match num_vehicles"):
            solve_vrp([], num_vehicles=2, vehicle_capacity=[500])

    def test_heterogeneous_capacities_must_be_positive_and_finite(self):
        with self.assertRaisesRegex(ValueError, "positive finite"):
            solve_vrp([], num_vehicles=2, vehicle_capacity=[500, 0])

    def test_four_vehicles_all_get_routes_when_feasible(self):
        bins = _bins(8)
        start = time.perf_counter()
        routes, meta = solve_vrp(
            bins,
            num_vehicles=4,
            vehicle_capacity=[1200, 900, 1500, 600],
            time_limit_seconds=5,
            return_meta=True,
        )
        elapsed = time.perf_counter() - start
        self.assertEqual(len(routes), 4)
        self.assertTrue(meta["all_vehicles_used"])
        self.assertEqual(meta["vehicles_used"], 4)
        for route in routes.values():
            self.assertGreater(len(route["route_bin_indices"]), 0)
        all_indices = [idx for r in routes.values() for idx in r["route_bin_indices"]]
        self.assertEqual(len(all_indices), len(set(all_indices)))
        self.assertEqual(sorted(all_indices), list(range(len(bins))))
        capacities = [1200, 900, 1500, 600]
        for idx, route in enumerate(routes.values()):
            self.assertLessEqual(route["total_load"], capacities[idx])
        self.assertLess(elapsed, 8.0)  # includes Python overhead; solver limit is 5s

    def test_four_vehicles_with_fewer_bins_assigns_feasible_non_empty_routes(self):
        bins = _bins(2)
        routes, meta = solve_vrp(
            bins,
            num_vehicles=4,
            vehicle_capacity=[1200, 900, 1500, 600],
            time_limit_seconds=5,
            return_meta=True,
        )
        self.assertEqual(len(routes), 4)
        self.assertFalse(meta["all_vehicles_used"])
        self.assertEqual(meta["vehicles_used"], 2)
        all_indices = [idx for r in routes.values() for idx in r["route_bin_indices"]]
        self.assertEqual(len(all_indices), 2)
        self.assertEqual(len(set(all_indices)), 2)

    def test_total_demand_exceeding_total_capacity_is_rejected(self):
        bins = [{"latitude": 12.9272, "longitude": 77.5271, "waste_volume": 100} for _ in range(6)]
        with self.assertRaisesRegex(ValueError, "Total collection demand"):
            solve_vrp(bins, num_vehicles=4, vehicle_capacity=[100, 100, 100, 100], time_limit_seconds=5)

    def test_no_eligible_bins_returns_empty(self):
        routes, meta = solve_vrp([], num_vehicles=4, vehicle_capacity=[1200, 900, 1500, 600], time_limit_seconds=5, return_meta=True)
        self.assertEqual(routes, {})
        self.assertEqual(meta["status"], "EMPTY")


if __name__ == "__main__":
    unittest.main()
