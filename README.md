# Gazebo Footstep Planner

A PyQt6 dashboard for comparing A*, Dijkstra, and obstacle-aware A* footstep plans in Gazebo Harmonic. The current mode plans 2D contact positions, foot headings and alternating left/right support.

## Run on an Apple Silicon Mac

From the repository root, with Pixi installed:

```sh
pixi install --locked
pixi run python main.py
```

The dashboard opens in **2D map** view, which uses a fixed palette when editing and planning. Select **View → Gazebo camera** to open an isolated Gazebo preview of the current world. Pixi activation configures the Ogre2 search path for the bundled installation. The preview stops when you return to the 2D map or close the app. If the camera is unavailable, the dashboard displays the map geometry and reports the issue below the map. Hover over that status for the preview log path.

## Plan and edit

1. Select a **Map**. Each preset has a suggested start and goal. To move either one, select **Start** or **Goal** above the map, set the heading in **Object angle**, and click the map.
2. Select a **Robot profile** and choose **A*** or **Dijkstra**. You can edit the fields in **Robot geometry** for a custom run. Click **Plan footsteps**. The result shows status, runtime, expanded states, step count, and cost when a plan exists.
3. Select **Search expansions** to inspect the frontier or **Footstep plan** to view the walking sequence. **Step** advances one state expansion or one footstep. **Play** advances the selected timeline and **Restart** rewinds it. At each planned stance the map shows the torso and the two feet labeled L and R at their contact locations. Use **Show robot** to toggle the current stance. Check **Show planned footprints** to see all selected L and R placements as soon as a plan is found. These placements stay visible throughout Step and Play, with the active landing highlighted. The playback panel shows the displacement and angle of the active step.
4. To edit a map, choose **Wall**, **Low**, or **Stone** above the map. Set the object's dimensions and orientation in the World panel, then click the target cell. Choose **Erase** and click an object, or right-click it, to remove the topmost object. The mouse wheel scrolls the panel while leaving selections and numbers unchanged. Stones are available in the stepping-stones world. Edits are kept per map for the current session.
5. Use **Export Gazebo SDF…** to save the edited world. The SDF contains static collision and visual geometry and a top-down camera.

The planner places oriented rectangular feet on a 10 cm grid with 30° heading increments. Admissible step length and width are measured in the support foot’s local frame. The torso is a rectangle centered between the two feet. The planner tests the feet and torso at each stance and samples the torso between stances. In stepping stones, the whole sole must fit on one pad. The planner checks every grid offset within the configured reach and turn limits for these landings. Use **Reset robot geometry** to restore the default profile. Low obstacles may be stepped over when both footprints clear them. This mode visualizes geometric plans and assumes the robot can execute valid transitions. Walking dynamics and 3D swing-foot trajectories are outside its scope.

A goal is a target torso center and heading, with 16 cm and 15° tolerances. Starts are aligned to the stance grid. The cost is the distance traveled by the stance center plus 0.065 per transition. A* uses a lower bound on remaining distance and transition count. Both planners receive the same successor graph and expansion budget. Add an entry to `PLANNERS` in `footstep.py` to expose another search method in the dashboard.

### Obstacle-aware A* variants

Four extra planners add an obstacle penalty to the A* estimate. Rays run from the stance center to the goal (`obstacle_rays.py`, `obstacle_heuristics.py`):

| Planner | Added cost |
| --- | --- |
| A* + obstacle count | One nominal footstep (forward reach + 0.065) for each wall or low obstacle the ray crosses |
| A* + obstacle thickness | Length of the ray inside each obstacle |
| A* + count + thickness | Both terms |
| A* + robot-width corridor | Both terms over three rays: center, and left and right edges one half torso width away. An obstacle hit by several rays counts once, with its thickest chord |

These penalties can overestimate, so the plans are not guaranteed optimal. Compare all planners on the presets with:

```sh
pixi run python benchmark.py --profile Standard --output docs/heuristic-benchmark.md
```

## Robot profiles

The saved profiles vary torso size, foot size and step reach. Short and long legs are modeled through forward and backward reach. The small bridge stones exclude the large-foot profile; the 0.50 m gate in Narrow passage excludes the wide-torso profile.

## Maps and comparisons

| Map | What to try |
| --- | --- |
| Stepping stones | Cross the zigzag bridge sections and turn on the larger platforms; walls and low obstacles flank the start and finish. Remove the stone at (1.90, 1.60), or set forward reach to 0.20 m, to break the first bridge. |
| Narrow passage | Navigate the approach baffles and pass through the only 0.50 m gate in the central divider. The wide torso cannot fit. |
| Sparse obstacles | Choose a route among 12 rotated walls and four low obstacles. Compare the goal-directed A* frontier with Dijkstra's. |
| U-shaped dead end | The open side of the central U faces the start, but the goal is behind its closed end. Route around its top or bottom. |
| Multi-corridor maze | A 10 × 10 m maze with 25 walls. A* needs about 88,000 expansions and A* + count + thickness about 4,800. Dijkstra hits the limit even with a 500,000 budget. |
| Scaled original benchmark | The 20 × 20 m obstacle layout from `obstacles.txt` is scaled to 10 × 10 m, with a longer start-to-goal route through the original clutter. |

All six presets are 10 × 10 m. The default expansion budget is 200,000; Dijkstra may reach it on the longer maps.

See [the preset map overview](docs/presets-overview.png) for the obstacle layouts and suggested start/goal positions.
| Original benchmark | The legacy obstacle layout is loaded from `obstacles.txt`. Set a new start and goal to try a longer run. |
| Cluttered comparison | Use **Standard**, the preset start and goal, and the default budget. Enable **Show planned footprints**. With 12 obstacles, A* and Dijkstra each choose three landing positions absent from the other plan. Both plans have eight steps and a cost of about 2.578. |

## Open the worlds directly in Gazebo

Choose an exported file, or write all presets from the command line:

```sh
pixi run python main.py --export-presets /tmp/footstep-worlds
pixi run gz sdf -k /tmp/footstep-worlds/stones.sdf
```

On macOS, start the server and Gazebo GUI in separate terminals. Use the same transport partition in both:

```sh
# Terminal 1
GZ_PARTITION=footstep_standalone pixi run gz sim -s -r /tmp/footstep-worlds/stones.sdf

# Terminal 2
GZ_PARTITION=footstep_standalone pixi run gz sim -g
```

## Test

```sh
pixi run python -m unittest discover -s tests -v
```
