# Module 3 — Directed route planning

Compare three routes for a single departure hour. The command prints JSON
and writes no files. Run from the directory containing `module_3_routing/`.

## Run independently

Python 3.12 alone can run the small **test graph**. Its distances and times
are fixed examples for demonstrating different objectives. They have no
connection to Chengdu measurements or model predictions.

```sh
python -m module_3_routing --demo
python -m module_3_routing --demo --start 4 --destination 0
```

The first command compares routes from 0 to 4. The second demonstrates
an unreachable destination. Demo mode uses no model, CSV or departure hour.

For model mode, use the root requirements and a trusted local Module 2
pipeline. The following example is for final execution after processing
and training. The CLI never trains a model.

```sh
python -m pip install -r requirements.txt
python -m module_3_routing --roads data/processed/full/roads.csv --model data/models/full/model.pkl --start 171 --destination 1888 --hour 8
```

These single-line commands also work in PowerShell with the Python
environment activated. Pickle can execute code. Only load your own trusted
model with matching package versions.

## Inputs and Python API

Module 1 supplies one row per directed road in `roads.csv`. Only these
columns are read. Extra fields, including any speed observations, are ignored.

| Column | Rule |
| --- | --- |
| `Link` | Unique positive integer |
| `Node_Start`, `Node_End` | Distinct nonnegative integers, unique as an ordered pair |
| `distance_km` | Positive finite distance in kilometres |

```python
from module_3_routing import load_graph, compare_routes

graph = load_graph("data/processed/full/roads.csv", "data/models/full/model.pkl", 8)
routes = compare_routes(graph, 171, 1888)
```

`load_graph` calls Module 2's `load_model` and `predict_batch` with an integer
hour from 0 through 23. Each positive finite prediction is attached to its
road in CSV order. All searches reuse the same weights. Rebuild the graph
when changing departure hour. For independent use with existing weights,
call `build_graph` with a list of `Edge(link, start, end, distance_km, time_min)`
objects. The adjacency dictionary stores each edge at `graph[start][end]`.
A reverse edge requires its own input record.

## Search and results

- **BFS** visits nodes in queue order, one layer at a time. The first path
  found uses the fewest links.
- **Dijkstra** expands the smallest accumulated distance in kilometres.
  Positive distances make the goal final when popped at its best cost.
- **A*** prioritizes elapsed minutes plus a lower bound on remaining minutes.
  At the goal or a dead end the bound is zero. Otherwise it is the cheapest
  outgoing time. Every route must take a first edge, so this bound never
  overestimates. For each edge from u to v, h(u) ≤ time(u,v) ≤ time(u,v) + h(v).
  This also makes the bound consistent. It can be weak on long routes.

The CLI includes `mode`, `hour`, `start`, `destination` and `routes`.
`compare_routes` returns the routes list in BFS, Dijkstra, A* order.
Each result has `algorithm`, `reachable`, ordered `nodes` and `links`,
`distance_km`, `time_min` and `link_count`. Both totals sum the exact
directed links in the path.

For identical known endpoints, the path contains one node, no links and
zero totals. For unreachable known endpoints, `reachable` is false, both
lists are empty and all three numeric totals are null (Python None).
Unknown nodes raise ValueError. Tied optimal routes may differ. Times stay
fixed even if a journey crosses an hour boundary. Model reliability outside
the observed hours is unverified.

## Tests and export

```sh
python -m unittest discover -s module_3_routing/tests -v
```

Tests use controlled weights and disposable models. For a separate repository,
copy this folder intact. Demo and in-memory searches use only the standard
library. For model mode and the complete tests, also copy the root requirements,
Git ignore rules and the Module 2 prediction package (`module_2_ml/__init__.py`
and `module_2_ml/prediction.py`). Install the requirements and supply the
processed CSV and trusted model locally. Keep both outside version control.
