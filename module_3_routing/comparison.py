"""Use exactly the same directed links and predictions for every search."""

from .algorithms import astar, bfs, dijkstra


def compare_routes(graph, start, goal):
    return [search(graph, start, goal) for search in (bfs, dijkstra, astar)]
