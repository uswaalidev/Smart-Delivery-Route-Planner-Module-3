"""Directed adjacency lists with one fixed prediction per link."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real


@dataclass(frozen=True)
class Edge:
    link: int
    start: int
    end: int
    distance_km: float
    time_min: float


def valid_node(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def build_graph(edges):
    graph = {}
    links = set()
    for edge in edges:
        if not valid_node(edge.link) or edge.link == 0:
            raise ValueError("Link must be a positive integer")
        if not valid_node(edge.start) or not valid_node(edge.end) or edge.start == edge.end:
            raise ValueError("Expected distinct nonnegative integer endpoints")
        for weight in (edge.distance_km, edge.time_min):
            if (not isinstance(weight, Real) or isinstance(weight, bool)
                    or not isfinite(weight) or weight <= 0):
                raise ValueError("Distance and time must be positive and finite")
        outgoing = graph.setdefault(edge.start, {})
        if edge.link in links or edge.end in outgoing:
            raise ValueError("Duplicate link ID or directed edge")
        links.add(edge.link)
        outgoing[edge.end] = edge
        graph.setdefault(edge.end, {})  # A destination may have no outgoing roads.
    if not graph:
        raise ValueError("Empty road network")
    return graph


def load_graph(roads_path, model_path, hour):
    """Only use trusted local Module 2 models."""
    import pandas as pd
    from module_2_ml import load_model, predict_batch

    if not valid_node(hour) or hour > 23:
        raise ValueError("Hour must be an integer from 0 to 23")
    columns = ["Link", "Node_Start", "Node_End", "distance_km"]
    roads = pd.read_csv(roads_path, usecols=columns)[columns]
    if roads.empty or roads.isna().any().any():
        raise ValueError("Missing road records or fields")
    model = load_model(model_path)
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Expected a fitted Module 2 predictor")
    minutes = predict_batch(model, roads, hour=hour)
    rows = roads.itertuples(index=False, name=None)
    return build_graph(Edge(*row, float(time)) for row, time in zip(rows, minutes, strict=True))


def demo_graph():
    """Test fixture only. The three objectives select different paths."""
    return build_graph([
        Edge(1, 0, 4, 8, 12),
        Edge(2, 0, 1, 1, 4), Edge(3, 1, 4, 1, 4),
        Edge(4, 0, 2, 2, 1), Edge(5, 2, 3, 2, 1), Edge(6, 3, 4, 2, 1),
    ])
