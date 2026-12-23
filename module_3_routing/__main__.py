"""Compare directed routes by hops, distance and predicted minutes."""

import argparse
import json
import pickle

from .comparison import compare_routes
from .graph import demo_graph, load_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use a fixed test graph")
    parser.add_argument("--roads", help="Module 1 roads.csv")
    parser.add_argument("--model", help="Trusted local Module 2 model.pkl")
    parser.add_argument("--start", type=int)
    parser.add_argument("--destination", type=int)
    parser.add_argument("--hour", type=int, choices=range(24))
    args = parser.parse_args()
    try:
        if args.demo:
            if any(x is not None for x in (args.roads, args.model, args.hour)):
                parser.error("Demo weights are fixed. Omit --roads, --model and --hour.")
            graph = demo_graph()
            start = 0 if args.start is None else args.start
            goal = 4 if args.destination is None else args.destination
            label = "TEST GRAPH ONLY - no Chengdu predictions"
        else:
            if None in (args.roads, args.model, args.start, args.destination, args.hour):
                parser.error("Use --demo or provide --roads --model --start --destination --hour")
            graph = load_graph(args.roads, args.model, args.hour)
            start, goal = args.start, args.destination
            label = "Model predictions"
        routes = compare_routes(graph, start, goal)
    except (ValueError, OSError, EOFError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(json.dumps(dict(mode=label, hour=args.hour, start=start, destination=goal,
                          routes=routes), indent=2))


if __name__ == "__main__":
    main()
