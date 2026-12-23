"""Deterministic routing checks. All model outputs here are test weights."""

import json
import math
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.dummy import DummyRegressor

from module_3_routing import Edge, build_graph, compare_routes, load_graph
from module_3_routing.graph import demo_graph


def reference_times(graph, start):
    """Independent time-weighted Dijkstra using a scan instead of a heap."""
    remaining = set(graph)
    times = dict.fromkeys(graph, math.inf)
    times[start] = 0
    while remaining:
        node = min(remaining, key=times.get)
        remaining.remove(node)
        for edge in graph[node].values():
            times[edge.end] = min(times[edge.end], times[node] + edge.time_min)
    return times


class RoutingTests(unittest.TestCase):
    def test_direction_and_objectives(self):
        graph = demo_graph()
        self.assertEqual(graph[4], {})
        self.assertEqual(graph[0][4], Edge(1, 0, 4, 8, 12))
        bfs, shortest, fastest = compare_routes(graph, 0, 4)
        self.assertEqual(bfs["nodes"], [0, 4])
        self.assertEqual(shortest["nodes"], [0, 1, 4])
        self.assertEqual(fastest["nodes"], [0, 2, 3, 4])

    def test_all_pairs(self):
        graph = demo_graph()
        edges = [edge for outgoing in graph.values() for edge in outgoing.values()]
        graph = build_graph(edges + [Edge(7, 3, 0, 1, 2), Edge(8, 5, 6, 1, 1)])
        for start in graph:
            times = reference_times(graph, start)
            for goal in graph:
                routes = compare_routes(graph, start, goal)
                for route in routes:
                    self.assertEqual(route["reachable"], math.isfinite(times[goal]))
                    if not route["reachable"]:
                        self.assertEqual(route["nodes"], [])
                        self.assertEqual(route["links"], [])
                        for field in ("distance_km", "time_min", "link_count"):
                            self.assertIsNone(route[field])
                        continue
                    nodes = route["nodes"]
                    self.assertEqual((nodes[0], nodes[-1]), (start, goal))
                    path = [graph[a][b] for a, b in zip(nodes, nodes[1:])]
                    self.assertEqual(route["links"], [e.link for e in path])
                    self.assertEqual(route["link_count"], len(path))
                    self.assertAlmostEqual(route["distance_km"], sum(e.distance_km for e in path))
                    self.assertAlmostEqual(route["time_min"], sum(e.time_min for e in path))
                    if start == goal:
                        self.assertEqual(nodes, [start])
                if math.isfinite(times[goal]):
                    self.assertAlmostEqual(routes[2]["time_min"], times[goal])

    def test_invalid_edges(self):
        edge = Edge(1, 0, 1, 1, 1)
        bad = [[], [edge, Edge(1, 1, 0, 1, 1)], [edge, Edge(2, 0, 1, 2, 2)],
               [Edge(0, 0, 1, 1, 1)], [Edge(1, -1, 1, 1, 1)],
               [Edge(1, 0, None, 1, 1)], [Edge(1, 1, 1, 1, 1)]]
        for value in (0, -1, math.inf, math.nan, None, True):
            bad.extend([[Edge(1, 0, 1, value, 1)], [Edge(1, 0, 1, 1, value)]])
        for edges in bad:
            with self.subTest(edges=edges), self.assertRaises(ValueError):
                build_graph(edges)

    def test_invalid_query(self):
        for node in (True, 5, -1, 1.5, "0"):
            with self.assertRaises(ValueError):
                compare_routes(demo_graph(), node, 0)
        for hour in (-1, 24, 8.5, None):
            with self.assertRaises(ValueError):
                load_graph("unused", "unused", hour)

    def test_demo_cli(self):
        output = subprocess.check_output(
            [sys.executable, "-m", "module_3_routing", "--demo"], text=True)
        report = json.loads(output)
        self.assertIn("TEST GRAPH", report["mode"])
        self.assertEqual([r["algorithm"] for r in report["routes"]], ["BFS", "Dijkstra", "A*"])

    def test_prediction_interface(self):
        # Pass through Module 2's real prediction function with a controlled predictor.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "roads.csv"
            path.write_text("Link,Node_Start,Node_End,distance_km\n1,0,1,2\n2,1,2,3\n")
            with patch("module_2_ml.load_model") as loader:
                model = loader.return_value
                model.predict.side_effect = lambda x: x.distance_km + x.hour
                graph = load_graph(path, "fixture.pkl", 8)
                routes = compare_routes(graph, 0, 2)
                loader.assert_called_once_with("fixture.pkl")
                model.predict.assert_called_once()
                self.assertEqual(list(model.predict.call_args.args[0]), ["distance_km", "hour"])
                self.assertTrue(all(r["time_min"] == 21 for r in routes))
            path.write_text("Link,Node_Start,Node_End,distance_km\n1,0,,2\n")
            with self.assertRaises(ValueError):
                load_graph(path, "unused", 8)

    def test_model_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            roads = Path(temp) / "roads.csv"
            roads.write_text("Link,Node_Start,Node_End,distance_km\n1,0,1,2\n")
            model = DummyRegressor().fit(pd.DataFrame({"distance_km": [2], "hour": [8]}), [3])
            path = Path(temp) / "fixture.pkl"
            path.write_bytes(pickle.dumps(model))
            output = subprocess.check_output([
                sys.executable, "-m", "module_3_routing", "--roads", str(roads),
                "--model", str(path), "--start", "0", "--destination", "1", "--hour", "8"
            ], text=True)
            self.assertEqual(json.loads(output)["routes"][2]["time_min"], 3)
