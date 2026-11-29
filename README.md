<h1 align="center">8-Puzzle Solver</h1>

<p align="center"> Solve the 8-puzzle with BFS, DFS, iterative deepening and A\*, then replay the solution step by step and compare how the algorithms behave. </p>

<div align="center">

[Features](#features) · [Quick start](#quick-start) · [Puzzle rules](#puzzle-rules) · [Search algorithms](#search-algorithms) · [Project structure](#project-structure)

</div>

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Requirements](#requirements)
- [Quick start](#quick-start)
  - [Install](#install)
  - [Run the app](#run-the-app)
- [Puzzle rules](#puzzle-rules)
  - [Entering a board](#entering-a-board)
- [Search algorithms](#search-algorithms)
  - [Metrics](#metrics)
  - [Comparing A\* heuristics](#comparing-a-heuristics)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Building](#building)
- [Tech stack](#tech-stack)

---

## Overview

8-Puzzle Solver is a [Flet](https://flet.dev) app written in Python that runs on desktop and mobile. You enter a starting board, pick a search algorithm and the app finds a path to the goal, shows the metrics of the search and lets you play the solution back on an animated board.

| Area                   | What you do                                               | What you get                                                                |
| ---------------------- | --------------------------------------------------------- | --------------------------------------------------------------------------- |
| **Setup**              | Type a board or press **Random board**, pick an algorithm | Live validation, including a check that the board is solvable               |
| **Board**              | Press **Play**, drag the slider or step with the arrows   | The solution animated tile by tile, at a speed you choose                   |
| **Path to goal**       | Read the moves                                            | The sequence of blank moves, with a button to save the full trace           |
| **Step-by-step trace** | Click any step                                            | A paged list of every board in the path, which jumps the board to that step |
| **Runs on this board** | Click a row                                               | A table of every algorithm you have run on the current board                |

## Features

- **Four search strategies** behind one interface: breadth-first search, depth-first search, iterative deepening DFS and A\*.
- **Two A\* heuristics**, Manhattan distance and Euclidean distance, with a one-click comparison of the two.
- **Animated playback** with play, pause, first, previous, next and last controls, a step slider and four speeds.
- **Search metrics** for every run: path cost, nodes expanded, goal and maximum depth, and running time.
- **Forgiving input** that accepts commas, spaces, semicolons or a bare string of digits, and explains what is wrong without flashing red while you are still typing.
- **Solvability check** that rejects boards with an odd number of inversions before any search starts.
- **Cancellable searches** that run off the UI thread, so the window stays responsive during long DFS runs.
- **Run history** for the current board, so you can switch between algorithms and compare them without searching again.
- **Trace export** to a `.txt` file with every step drawn as a 3 × 3 grid.
- **Works on mobile** with a responsive layout and a board sized to fit a 320 px wide phone.

## Requirements

| Requirement                                     | Needed for      | Notes                                                                     |
| ----------------------------------------------- | --------------- | ------------------------------------------------------------------------- |
| [Python](https://www.python.org/) 3.12 or newer | Everything      | `pyproject.toml` says 3.10, but the code imports `typing.override` (3.12) |
| [uv](https://docs.astral.sh/uv/)                | Everything      | Manages the environment and packages from `pyproject.toml` and `uv.lock`  |
| A target platform                               | Running the app | Windows, macOS or Linux for desktop, Android or iOS for mobile            |

## Quick start

### Install

```bash
git clone https://github.com/TarekSaeed0/eight-puzzle-solver
cd eight-puzzle-solver
uv sync
```

### Run the app

```bash
uv run flet run
```

or run the entry point directly:

```bash
uv run python src/main.py
```

| Control                    | What it does                                                                                         |
| -------------------------- | ---------------------------------------------------------------------------------------------------- |
| **Initial state**          | The nine tile values, with `0` as the blank. Starts as `1,2,5,3,4,0,6,7,8`.                          |
| **Search algorithm**       | BFS, DFS, Iterative Deepening DFS, A\* (Manhattan) or A\* (Euclidean). A\* Manhattan is the default. |
| **Solve**                  | Runs the chosen algorithm on the current board. <kbd>Enter</kbd> in the text field does the same.    |
| **Compare A\* heuristics** | Runs A\* with both heuristics on the same board and shows them side by side.                         |
| **Random board**           | Generates a solvable board by making 20 random moves away from the goal.                             |
| **Cancel**                 | Stops a running search at its next step.                                                             |

> On Android and iOS the save dialog closes without reporting where the trace went, so the app only says that it was saved if you picked a location.

> DFS and iterative deepening can take a long time on hard boards, and DFS usually returns a path much longer than the shortest one.

## Puzzle rules

The board is a 3 × 3 grid with eight numbered tiles and one blank, written as nine values from left to right, top to bottom.

- The goal is `0,1,2,3,4,5,6,7,8`: the blank in the top-left corner, then the tiles in order.
- A move slides the blank **Up**, **Down**, **Left** or **Right** into a neighbouring cell. The tile that was there takes its place.
- Every move costs 1, so the cost of a path equals its number of moves.
- A board is solvable only if the number of inversions among the tiles (ignoring the blank) is even.

### Entering a board

| Input               | Accepted as                  |
| ------------------- | ---------------------------- |
| `1,2,5,3,4,0,6,7,8` | Comma separated values       |
| `1 2 5 3 4 0 6 7 8` | Space separated values       |
| `125340678`         | A bare string of nine digits |

Semicolons also work as separators. The field shows a message for each problem it finds:

| Problem                    | Message shown                                                      |
| -------------------------- | ------------------------------------------------------------------ |
| Fewer than 9 values so far | A neutral progress note, such as `4 of 9 values entered...`        |
| A value that is not 0 to 8 | Only the digits 0-8 are allowed                                    |
| A repeated digit           | Each digit must appear exactly once, with the repeated ones listed |
| More than 9 values         | Too many values                                                    |
| An unsolvable board        | Unsolvable board, with a hint to swap any two tiles                |

## Search algorithms

| Algorithm               | Picks next                                 | Finds the shortest path? | Notes                                                                               |
| ----------------------- | ------------------------------------------ | ------------------------ | ----------------------------------------------------------------------------------- |
| **BFS**                 | The oldest node in the frontier (FIFO)     | Yes                      | Every move costs 1, so the first goal it reaches is the shallowest.                 |
| **DFS**                 | The newest node in the frontier (LIFO)     | No                       | Fast to start, but the path it finds can be very long.                              |
| **Iterative deepening** | Depth-limited DFS with a growing limit     | Yes                      | Re-explores a state when it is reached at a shallower depth than before.            |
| **A\* Manhattan**       | Lowest cost so far plus Manhattan distance | Yes                      | Sums each tile's row and column distance from its goal cell. Admissible.            |
| **A\* Euclidean**       | Lowest cost so far plus Euclidean distance | Yes                      | Sums each tile's straight-line distance from its goal cell. Admissible, but weaker. |

All of them are graph searches: a state is expanded at most once. A\* also replaces a queued node when it finds a cheaper route to the same state. Ties in A\* are broken by the board tuple, so results are repeatable.

> `UniformCostSearchAlgorithm` exists in `search/algorithm.py` but is not offered in the app.

### Metrics

| Metric                 | Meaning                                                                                   |
| ---------------------- | ----------------------------------------------------------------------------------------- |
| **Cost of path**       | Total cost of the solution, which is its number of moves                                  |
| **Nodes expanded**     | How many nodes had their successors generated. Iterative deepening counts every iteration |
| **Depth (goal / max)** | Depth of the goal node, and the deepest node the search pushed or expanded                |
| **Running time**       | Wall-clock time of the search, shown in ms or s                                           |

### Comparing A\* heuristics

**Compare A\* heuristics** runs both versions on the current board and reports nodes expanded, path cost, depth and time for each. Both heuristics never overestimate, so both return an optimal path. Manhattan distance is never smaller than Euclidean distance for any board, so it is the tighter estimate and usually expands fewer nodes.

## How it works

```mermaid
flowchart LR
    A["Board input<br/>(validated, solvable)"] --> B["EightPuzzleProblem<br/>(moves, goal, heuristic)"]
    B --> C["SearchAlgorithm<br/>(BFS, DFS, IDDFS, A*)"]
    C <-->|"push, pop, replace"| D["Frontier<br/>(stack, queue, heap)"]
    C -->|"search events"| E["Observers"]
    E --> F["PuzzleMetricsObserver<br/>(path and metrics)"]
    E --> G["CancelObserver<br/>(stops the search)"]
    F --> H["Flet UI<br/>(board, trace, history)"]
    H --> I["Trace .txt export"]
```

The code is split into a generic `search` package and the Flet UI in `main.py`. The package defines a `SearchProblem` (initial state, goal test, successors, heuristic) and a `Frontier` that decides the search order, so a new puzzle or a new strategy is a small subclass. Algorithms do not know about the UI: they emit events (started, popped, pushed, replaced, skipped, expanded, ended) to any number of attached observers. The app uses that to collect metrics and to cancel a search from another thread, and the same mechanism could drive a live visualisation.

## Project structure

```
eight-puzzle-solver/
├── pyproject.toml                # Dependencies, Ruff and Flet settings
├── uv.lock
└── src/
    ├── main.py                   # Flet UI: setup, board, playback, trace, history
    ├── assets/
    │   └── icon.png              # App icon
    └── search/
        ├── problem.py            # SearchProblem and Successor interfaces
        ├── puzzle.py             # EightPuzzleProblem, heuristics, solvability, random boards
        ├── node.py               # Search node and path reconstruction
        ├── frontier.py           # Stack, queue and indexed priority-queue frontiers
        ├── algorithm.py          # BFS, DFS, IDDFS, uniform-cost and A*
        ├── event.py              # Search lifecycle events
        ├── observer.py           # SearchObserver interface
        └── metrics.py            # Collects cost, depth, node count and time
```

## Building

`flet-cli` and `flet-desktop` are in the dev dependencies, so you can build a release with Flet. For desktop:

```bash
uv run flet build windows  # Windows
uv run flet build macos    # macOS
uv run flet build linux    # Linux
```

For mobile, build an Android package or an iOS app:

```bash
uv run flet build apk  # Android APK
uv run flet build aab  # Android App Bundle
uv run flet build ipa  # iOS (needs macOS)
```

See the [Flet publishing docs](https://flet.dev/docs/publish) for the toolchain each target needs and for other targets.

## Tech stack

[Python](https://www.python.org) · [Flet](https://flet.dev) · [uv](https://docs.astral.sh/uv/) · [Ruff](https://docs.astral.sh/ruff/)
