"""Search a directed graph, then reconstruct both totals from the same edges."""

from collections import deque
from heapq import heappop, heappush
from math import inf

from .graph import valid_node


def check_nodes(graph, start, goal):
    for node in (start, goal):
        if not valid_node(node) or node not in graph:
            raise ValueError(f"Unknown or invalid node: {node}")


def result(name, parent, goal):
    if goal not in parent:
        return dict(algorithm=name, reachable=False, nodes=[], links=[],
                    distance_km=None, time_min=None, link_count=None)
    edges = []
    node = goal
    while parent[node] is not None:
        edge = parent[node]
        edges.append(edge)
        node = edge.start
    edges.reverse()
    return dict(algorithm=name, reachable=True,
                nodes=[node] + [e.end for e in edges],
                links=[e.link for e in edges],
                distance_km=sum(e.distance_km for e in edges),
                time_min=sum(e.time_min for e in edges), link_count=len(edges))


def bfs(graph, start, goal):
    check_nodes(graph, start, goal)
    queue = deque([start])
    parent = {start: None}
    while queue:
        node = queue.popleft()
        if node == goal:
            break
        for end, edge in graph[node].items():
            if end not in parent:
                parent[end] = edge
                queue.append(end)
    return result("BFS", parent, goal)


def dijkstra(graph, start, goal):
    check_nodes(graph, start, goal)
    distance = {start: 0}
    parent = {start: None}
    queue = [(0, start)]
    while queue:
        km, node = heappop(queue)
        if km > distance[node]:
            continue
        if node == goal:
            break
        for end, edge in graph[node].items():
            candidate = km + edge.distance_km
            if candidate < distance.get(end, inf):
                distance[end] = candidate
                parent[end] = edge
                heappush(queue, (candidate, end))
    return result("Dijkstra", parent, goal)


def astar(graph, start, goal):
    check_nodes(graph, start, goal)

    def lower_bound(node):
        # Every nonempty path must pay for at least its first outgoing link.
        if node == goal:
            return 0
        return min((e.time_min for e in graph[node].values()), default=0)

    elapsed = {start: 0}
    parent = {start: None}
    queue = [(lower_bound(start), 0, start)]
    while queue:
        _, minutes, node = heappop(queue)
        if minutes > elapsed[node]:
            continue
        if node == goal:
            break
        for end, edge in graph[node].items():
            candidate = minutes + edge.time_min
            if candidate < elapsed.get(end, inf):
                elapsed[end] = candidate
                parent[end] = edge
                heappush(queue, (candidate + lower_bound(end), candidate, end))
    return result("A*", parent, goal)
