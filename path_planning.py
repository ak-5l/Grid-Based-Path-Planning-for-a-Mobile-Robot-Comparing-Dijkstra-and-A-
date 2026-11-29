"""
KURC General Member Selection 2026 - Track 07
Algorithms, Path Planning & Computational Modelling

Compares Dijkstra's algorithm and A* for finding the shortest path for a
mobile robot on a 2D occupancy grid (4-connected moves, every move costs 1).

Run:   python path_planning.py
Needs: numpy, matplotlib   (pip install numpy matplotlib)
Output: figures/scenarios.png, figures/benchmark.png, results.txt
"""

import heapq
import os
import random
import statistics
import time
from collections import deque

import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt

FREE, WALL = 0, 1
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # down, up, right, left


# --------------------------------------------------------------------------
# 1. Heuristics
# --------------------------------------------------------------------------
def manhattan(a, b):
    """Estimated remaining cost: |dx| + |dy|. Never over-estimates on a
    4-connected grid with unit costs, so A* stays optimal."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def zero(a, b):
    """No estimate at all. A* with this heuristic IS Dijkstra's algorithm."""
    return 0


# --------------------------------------------------------------------------
# 2. The search (one function, two algorithms)
# --------------------------------------------------------------------------
def search(grid, start, goal, h):
    """Best-first search ordered by f(n) = g(n) + h(n).

    g(n): cost of the best known path from start to n
    h(n): heuristic estimate of the cost from n to goal

    Returns (path, cost, expanded) where `expanded` is the set of cells that
    were taken out of the priority queue and processed. path is None if the
    goal cannot be reached.
    """
    rows, cols = grid.shape
    g = {start: 0}
    parent = {start: None}
    frontier = [(h(start, goal), h(start, goal), start)]  # (f, h, cell)
    expanded = set()

    while frontier:
        _, _, cur = heapq.heappop(frontier)  # cell with the smallest f
        if cur in expanded:  # stale duplicate entry, skip it
            continue
        expanded.add(cur)

        if cur == goal:  # rebuild the path by walking back through parents
            path = []
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return path[::-1], g[goal], expanded

        for dr, dc in MOVES:
            nxt = (cur[0] + dr, cur[1] + dc)
            r, c = nxt
            if not (0 <= r < rows and 0 <= c < cols) or grid[r, c] == WALL:
                continue
            new_g = g[cur] + 1
            if nxt not in g or new_g < g[nxt]:  # found a cheaper way to nxt
                g[nxt] = new_g
                parent[nxt] = cur
                hn = h(nxt, goal)
                heapq.heappush(frontier, (new_g + hn, hn, nxt))

    return None, None, expanded  # goal unreachable


def dijkstra(grid, start, goal):
    return search(grid, start, goal, zero)


def astar(grid, start, goal):
    return search(grid, start, goal, manhattan)


def bfs_length(grid, start, goal):
    """Independent check: with unit costs, breadth-first search also gives the
    shortest path length. Used only to verify the two algorithms."""
    rows, cols = grid.shape
    dist = {start: 0}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            return dist[cur]
        for dr, dc in MOVES:
            nxt = (cur[0] + dr, cur[1] + dc)
            r, c = nxt
            if 0 <= r < rows and 0 <= c < cols and grid[r, c] == FREE and nxt not in dist:
                dist[nxt] = dist[cur] + 1
                queue.append(nxt)
    return None


# --------------------------------------------------------------------------
# 3. Maps
# --------------------------------------------------------------------------
def random_grid(rows, cols, density, seed, start, goal):
    rng = random.Random(seed)
    grid = np.zeros((rows, cols), dtype=int)
    for r in range(rows):
        for c in range(cols):
            if rng.random() < density:
                grid[r, c] = WALL
    grid[start] = FREE
    grid[goal] = FREE
    return grid


def scenario_open():
    grid = np.zeros((30, 30), dtype=int)
    return "A: open field", grid, (2, 2), (27, 27)


def scenario_random():
    start, goal = (0, 0), (39, 39)
    seed = 1
    while True:  # first seed that gives a solvable map
        grid = random_grid(40, 40, 0.25, seed, start, goal)
        if bfs_length(grid, start, goal) is not None:
            return f"B: 25% random obstacles (seed {seed})", grid, start, goal
        seed += 1


def scenario_wall():
    grid = np.zeros((40, 40), dtype=int)
    grid[0:34, 20] = WALL  # long vertical wall, gap at the bottom (rows 34-39)
    return "C: wall with a gap", grid, (10, 5), (10, 34)


# --------------------------------------------------------------------------
# 4. Timing helper and drawing
# --------------------------------------------------------------------------
def timed(fn, grid, start, goal, repeats=3):
    """Run fn several times and return its result plus the median time (ms)."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn(grid, start, goal)
        times.append((time.perf_counter() - t0) * 1000)
    return result, statistics.median(times)


def draw(ax, grid, start, goal, expanded, path, title):
    rows, cols = grid.shape
    img = np.ones((rows, cols, 3))                       # white = free
    img[grid == WALL] = (0.15, 0.15, 0.2)                # dark = obstacle
    for (r, c) in expanded:
        img[r, c] = (0.72, 0.84, 0.95)                   # light blue = explored
    ax.imshow(img, interpolation="nearest")
    if path:
        ax.plot([p[1] for p in path], [p[0] for p in path], color="red", lw=1.8)
    ax.scatter(start[1], start[0], c="green", s=45, zorder=3)
    ax.scatter(goal[1], goal[0], c="orange", s=45, zorder=3, edgecolors="black")
    ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


# --------------------------------------------------------------------------
# 5. Experiment 1: three hand-picked scenarios -> figures/scenarios.png
# --------------------------------------------------------------------------
def run_scenarios(out):
    scenarios = [scenario_open(), scenario_random(), scenario_wall()]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.9))
    out.append("EXPERIMENT 1 - three scenarios")
    out.append(f"{'scenario':<38}{'algorithm':<10}{'length':>7}{'expanded':>10}{'time(ms)':>10}")
    for col, (name, grid, start, goal) in enumerate(scenarios):
        for row, (label, fn) in enumerate([("Dijkstra", dijkstra), ("A*", astar)]):
            (path, cost, expanded), ms = timed(fn, grid, start, goal)
            assert cost == bfs_length(grid, start, goal)  # correctness check
            draw(axes[row, col], grid, start, goal, expanded, path,
                 f"{label} | map {name}\nlength={cost}, expanded={len(expanded)}")
            out.append(f"{name:<38}{label:<10}{cost:>7}{len(expanded):>10}{ms:>10.2f}")
    fig.tight_layout()
    fig.savefig("figures/scenarios.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 6. Experiment 2: many random maps at different obstacle densities
# --------------------------------------------------------------------------
def run_benchmark(out, size=50, maps_per_density=200):
    densities = [0.0, 0.1, 0.2, 0.3, 0.35]
    start, goal = (0, 0), (size - 1, size - 1)
    stats = {"dij_nodes": [], "ast_nodes": [], "dij_ms": [], "ast_ms": [], "solved": []}

    out.append("")
    out.append(f"EXPERIMENT 2 - {maps_per_density} random {size}x{size} maps per density, "
               f"start (0,0) -> goal ({size-1},{size-1})")
    out.append(f"{'density':>8}{'solvable':>10}{'Dij nodes':>11}{'A* nodes':>10}"
               f"{'Dij ms':>9}{'A* ms':>8}{'A* saving':>11}")
    for d in densities:
        dn, an, dt, at = [], [], [], []
        for seed in range(maps_per_density):
            grid = random_grid(size, size, d, seed, start, goal)
            optimal = bfs_length(grid, start, goal)
            if optimal is None:  # unsolvable map: skip
                continue
            (p1, c1, e1), t1 = timed(dijkstra, grid, start, goal)
            (p2, c2, e2), t2 = timed(astar, grid, start, goal)
            assert c1 == c2 == optimal  # both must find the optimal length
            dn.append(len(e1)); an.append(len(e2)); dt.append(t1); at.append(t2)
        stats["solved"].append(len(dn))
        stats["dij_nodes"].append(statistics.mean(dn))
        stats["ast_nodes"].append(statistics.mean(an))
        stats["dij_ms"].append(statistics.median(dt))
        stats["ast_ms"].append(statistics.median(at))
        saving = 100 * (1 - stats["ast_nodes"][-1] / stats["dij_nodes"][-1])
        out.append(f"{d:>8.2f}{len(dn):>10}{stats['dij_nodes'][-1]:>11.0f}{stats['ast_nodes'][-1]:>10.0f}"
                   f"{stats['dij_ms'][-1]:>9.2f}{stats['ast_ms'][-1]:>8.2f}{saving:>10.0f}%")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    a1.plot(densities, stats["dij_nodes"], "o-", label="Dijkstra")
    a1.plot(densities, stats["ast_nodes"], "s-", label="A* (Manhattan)")
    a1.set_xlabel("obstacle density"); a1.set_ylabel("mean nodes expanded")
    a1.set_title("Search effort", fontsize=10); a1.legend(); a1.grid(alpha=0.3)
    a2.plot(densities, stats["dij_ms"], "o-", label="Dijkstra")
    a2.plot(densities, stats["ast_ms"], "s-", label="A* (Manhattan)")
    a2.set_xlabel("obstacle density"); a2.set_ylabel("median run time (ms)")
    a2.set_title("Execution time (pure Python)", fontsize=10); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/benchmark.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    lines = []
    run_scenarios(lines)
    run_benchmark(lines)
    lines.append("")
    lines.append("All runs: Dijkstra and A* returned the same path length as the BFS check.")
    text = "\n".join(lines)
    print(text)
    with open("results.txt", "w") as f:
        f.write(text + "\n")
