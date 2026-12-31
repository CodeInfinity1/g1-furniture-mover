#!/bin/bash
# Makes the films of the README. The second one takes a few minutes: the paper's planner is slow.
set -e
cd "$(dirname "$0")/.."
film="python -m mover.film"

# One goal after another, twice as fast as in reality
$film box --direction 0 --seed 3 --goals 0.5 1.3 -1.2 1.3 -1.2 -0.2 --limit 60 \
  --view -0.4 0.6 0.2 4.9 90 -45 --size 720 400 --speed 2 --per-second 12.5 --out docs/box.gif

# The same job for two planners
$film box --planners paper_fast network --titles "The paper's planner" "With the value network" \
  --direction 90 --seed 1 --limit 12 --size 420 320 --speed 2 --per-second 12.5 --out docs/side_by_side.gif

# Other things to move
$film chair table --titles "Chair" "Table" --direction 135 --seed 1 \
  --view -1.1 0.2 0.3 4.2 50 -38 --size 420 320 --speed 2 --per-second 12.5 --out docs/chair_and_table.gif
