"""Compare every planner in PLANNERS on the preset maps.

    pixi run python benchmark.py [--profile NAME ...] [--budget N] [--output FILE]

Prints one Markdown table per map. "Cost ×" is the plan cost divided by the
optimal cost that A* and Dijkstra agree on.
"""

import argparse
from pathlib import Path

from footstep import PLANNERS, ROBOT_PROFILES, Status, plan
from world import presets


COLUMNS = ("Planner", "Status", "Expanded", "Time (ms)", "Steps", "Cost", "Cost ×")


def run(world, robot, budget):
    return {
        name: plan(world, robot, world.start, world.goal, name, budget=budget, record=False)
        for name in PLANNERS
    }


def optimal_cost(results):
    costs = [results[name].cost for name in ("A*", "Dijkstra")
             if name in results and results[name].status is Status.FOUND]
    return min(costs) if costs else None


def rows(results):
    best = optimal_cost(results)
    for name, result in results.items():
        found = result.status is Status.FOUND
        yield (
            name,
            result.status.value,
            f"{result.expanded:,}",
            f"{result.milliseconds:,.0f}",
            str(len(result.path) - 1) if found else "–",
            f"{result.cost:.3f}" if found else "–",
            f"{result.cost / best:.3f}" if found and best else "–",
        )


def table(results):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(row) + " |" for row in rows(results)]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", action="append", choices=list(ROBOT_PROFILES),
                        help="Robot profile to test (repeatable; default: Standard)")
    parser.add_argument("--budget", type=int, default=120_000)
    parser.add_argument("--output", type=Path, help="Also write the report to this file")
    args = parser.parse_args()

    sections = []
    for profile in args.profile or ["Standard"]:
        robot = ROBOT_PROFILES[profile]
        for world in presets():
            title = f"### {world.name} · {profile}"
            print(title, flush=True)
            report = table(run(world, robot, args.budget))
            print(report + "\n", flush=True)
            sections.append(f"{title}\n\n{report}\n")
    if args.output:
        args.output.write_text("\n".join(sections))


if __name__ == "__main__":
    main()
