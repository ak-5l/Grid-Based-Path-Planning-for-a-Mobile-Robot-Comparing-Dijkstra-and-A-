# Dijkstra vs A* grid path planning

Compares Dijkstra's algorithm and A* (Manhattan heuristic) for finding the shortest path
on a 2D occupancy grid (4-connected moves, unit cost).

## Run
```
pip install numpy matplotlib
python path_planning.py
```
Creates `figures/scenarios.png`, `figures/benchmark.png` and `results.txt`.
Runs in a few seconds. Every run checks both algorithms against an independent BFS.

## Files
- `path_planning.py` - the whole program (search, maps, experiments, plots)
- `results.txt` - output of the last run
- `figures/` - images used in the report
