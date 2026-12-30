import numpy as np
from ortools.constraint_solver import routing_enums_pb2, pywrapcp


def create_distance_matrix(locations):
    """Calculates pairwise Euclidean distances between bin coordinates."""
    num_locs = len(locations)
    dist_matrix = np.zeros((num_locs, num_locs))
    for i in range(num_locs):
        for j in range(num_locs):
            if i != j:
                # Scaled distance to simulate city block distances
                dist_matrix[i][j] = (
                    np.linalg.norm(
                        np.array(locations[i]) - np.array(locations[j])
                    )
                    * 100000
                )
    return dist_matrix.astype(int).tolist()


def _extract_routes(data, manager, routing, solution):
    routes = {}
    for vehicle_id in range(data["num_vehicles"]):
        index = routing.Start(vehicle_id)
        route = []
        route_load = 0
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_load += data["demands"][node_index]
            if node_index != 0:  # Exclude depot from bin list
                route.append(node_index - 1)  # Adjust back to bin index
            index = solution.Value(routing.NextVar(index))
        routes[f"Vehicle_{vehicle_id + 1}"] = {
            "route_bin_indices": route,
            "total_load": route_load,
        }
    return routes


def _solve_model(data, manager, routing, time_limit_seconds, require_all_vehicles=False):
    """Solve a configured routing model and return (solution, status_name)."""
    # Require as many vehicles as feasible to visit at least one bin.
    if require_all_vehicles:
        target_used = min(data["num_vehicles"], max(0, len(data["demands"]) - 1))
        count_callback_index = routing.RegisterUnaryTransitCallback(
            lambda from_index: 0 if manager.IndexToNode(from_index) == 0 else 1
        )
        routing.AddDimension(
            count_callback_index,
            0,  # no slack
            len(data["demands"]),  # max stops
            True,  # start at zero
            "Count",
        )
        count_dimension = routing.GetDimensionOrDie("Count")
        for vehicle_id in range(target_used):
            end_index = routing.End(vehicle_id)
            count_dimension.CumulVar(end_index).SetMin(1)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.FromSeconds(int(max(1, time_limit_seconds)))

    solution = routing.SolveWithParameters(search_parameters)
    status_code = routing.status()
    status_enum = getattr(routing_enums_pb2, "RoutingSearchStatus", None) or getattr(routing_enums_pb2, "RoutingModelStatus", None)
    status_names = {}
    for name in (
        "ROUTING_NOT_SOLVED",
        "ROUTING_SUCCESS",
        "ROUTING_PARTIAL_SUCCESS_LOCAL_OPTIMUM_NOT_REACHED",
        "ROUTING_FAIL",
        "ROUTING_FAIL_TIMEOUT",
        "ROUTING_INVALID",
        "ROUTING_INFEASIBLE",
    ):
        value = None
        if status_enum is not None:
            value = getattr(status_enum, name, None)
        if value is None:
            value = getattr(routing_enums_pb2, name, None)
        if value is not None:
            status_names[value] = name.replace("ROUTING_", "")
    status_name = status_names.get(status_code, f"STATUS_{status_code}")
    return solution, status_name


def _build_model(data):
    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]), data["num_vehicles"], data["depot"]
    )
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data["distance_matrix"][from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return data["demands"][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data["vehicle_capacities"],  # vehicle maximum capacities
        True,  # start capacity at zero
        "Capacity",
    )
    return manager, routing


def solve_vrp(bins_data, num_vehicles=2, vehicle_capacity=1000, depot_location=None, time_limit_seconds=5, return_meta=False):
    """Solves the Capacitated Vehicle Routing Problem (CVRP) using Google OR-Tools.

    :param bins_data: List of dicts containing 'latitude', 'longitude', and
    'waste_volume'
    :param num_vehicles: Number of available collection trucks
    :param vehicle_capacity: Capacity limit per truck
    :param depot_location: [lat, lon] depot/start point (defaults to RR Nagar depot)
    :param time_limit_seconds: solver time limit in seconds
    :param return_meta: when True, returns (routes, meta)
    :return: Dict containing routes and total distance
    """
    if not isinstance(bins_data, list):
        raise TypeError("bins_data must be a list")
    if not isinstance(num_vehicles, int) or isinstance(num_vehicles, bool) or num_vehicles < 1:
        raise ValueError("num_vehicles must be a positive integer")
    if isinstance(vehicle_capacity, (list, tuple)):
        if len(vehicle_capacity) != num_vehicles:
            raise ValueError("vehicle_capacity list must match num_vehicles")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not np.isfinite(value)
            or value <= 0
            for value in vehicle_capacity
        ):
            raise ValueError("every vehicle capacity must be a positive finite number")
        vehicle_capacities = list(vehicle_capacity)
    else:
        if not isinstance(vehicle_capacity, (int, float)) or isinstance(vehicle_capacity, bool) or not np.isfinite(vehicle_capacity) or vehicle_capacity <= 0:
            raise ValueError("vehicle_capacity must be a positive finite number or a per-vehicle list")
        vehicle_capacities = [vehicle_capacity] * num_vehicles
    if not bins_data:
        empty = {}
        if return_meta:
            return empty, {"all_vehicles_used": True, "vehicles_used": 0, "status": "EMPTY", "time_limit_seconds": time_limit_seconds}
        return empty

    for index, bin_record in enumerate(bins_data):
        if not isinstance(bin_record, dict):
            raise TypeError(f"bin record {index} must be a dictionary")
        for key, low, high in (("latitude", -90, 90), ("longitude", -180, 180)):
            value = bin_record.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"bin record {index} has invalid {key}")
        demand = bin_record.get("waste_volume", 50)
        if not isinstance(demand, (int, float)) or isinstance(demand, bool) or not np.isfinite(demand) or demand < 0:
            raise ValueError(f"bin record {index} has invalid waste_volume")
        if demand > max(vehicle_capacities):
            raise ValueError(f"bin record {index} exceeds vehicle capacity")

    # Depot is assumed at index 0 (RR Nagar operations depot / waste hub)
    if depot_location is None:
        depot_location = [12.9249, 77.5195]
    locations = [list(depot_location)] + [
        [b["latitude"], b["longitude"]] for b in bins_data
    ]

    # Demands in liters (0 for depot)
    demands = [0] + [int(b.get("waste_volume", 50)) for b in bins_data]

    total_demand = sum(demands)
    total_capacity = sum(vehicle_capacities)
    if total_demand > total_capacity:
        raise ValueError(
            f"Total collection demand ({total_demand} L) exceeds total available vehicle capacity ({total_capacity} L)."
        )

    distance_matrix = create_distance_matrix(locations)

    # Setup OR-Tools Data Model
    data = {
        "distance_matrix": distance_matrix,
        "demands": demands,
        "vehicle_capacities": vehicle_capacities,
        "num_vehicles": num_vehicles,
        "depot": 0,
    }

    solution = None
    status_name = "NOT_SOLVED"
    target_used = min(num_vehicles, len(bins_data))
    try_force_all = target_used >= 2  # worth trying to spread work across vehicles

    # First attempt: use as many vehicles as feasible (one non-empty route per vehicle).
    if try_force_all:
        manager, routing = _build_model(data)
        primary_limit = max(1, min(int(time_limit_seconds), 2))
        solution, status_name = _solve_model(data, manager, routing, primary_limit, require_all_vehicles=True)
        if solution is not None:
            routes = _extract_routes(data, manager, routing, solution)
            used = sum(1 for info in routes.values() if info["route_bin_indices"])
            if used >= target_used:
                meta = {
                    "all_vehicles_used": used == num_vehicles,
                    "vehicles_used": used,
                    "status": status_name,
                    "time_limit_seconds": time_limit_seconds,
                }
                return (routes, meta) if return_meta else routes
            # Fall through to relaxed solve if not enough vehicles were used.
            solution = None

    # Fallback: allow unused vehicles (best feasible solution).
    manager, routing = _build_model(data)
    fallback_limit = max(1, int(time_limit_seconds))
    solution, status_name = _solve_model(data, manager, routing, fallback_limit, require_all_vehicles=False)

    if solution is None:
        raise RuntimeError(
            f"No feasible collection routes found for the supplied bins and capacity (solver status: {status_name})."
        )

    routes = _extract_routes(data, manager, routing, solution)
    meta = {
        "all_vehicles_used": all(info["route_bin_indices"] for info in routes.values()),
        "vehicles_used": sum(1 for r in routes.values() if r["route_bin_indices"]),
        "status": status_name,
        "time_limit_seconds": time_limit_seconds,
    }
    return (routes, meta) if return_meta else routes


if __name__ == "__main__":
    print("Testing Route Optimization Module...")
    # Sample bins needing pickup
    sample_bins = [
        {"latitude": 12.9272, "longitude": 77.5271, "waste_volume": 180},
        {"latitude": 12.9155, "longitude": 77.5190, "waste_volume": 400},
        {"latitude": 12.9305, "longitude": 77.5095, "waste_volume": 250},
        {"latitude": 12.9185, "longitude": 77.5055, "waste_volume": 320},
    ]

    optimized_routes = solve_vrp(
        sample_bins, num_vehicles=2, vehicle_capacity=600
    )
    for vehicle, info in optimized_routes.items():
        print(
            f"{vehicle}: Bins to visit {info['route_bin_indices']} | Total Load: {info['total_load']} L"
        )
