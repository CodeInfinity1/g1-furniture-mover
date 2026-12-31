#!/bin/bash
# Repeats every experiment of the README. On two processor cores, that takes about five hours. Most of
# it goes into the paper's planner, which needs much longer than real time there.
set -e
cd "$(dirname "$0")/.."
mkdir -p results runs
rm -f results/*.csv
evaluate="python -m mover.evaluate"

# In real time. Nothing else should be running.
for scene in box chair table; do
  $evaluate $scene network --live --tries 3 --out results/live.csv
done

# Goals in eight directions, without and with the network
for scene in box chair table; do
  $evaluate $scene network --tries 10 --out results/directions.csv
  $evaluate $scene straight --tries 10 --out results/directions.csv
  $evaluate $scene small --tries 5 --out results/directions.csv
done

# The paper's own four tasks
for scene in box chair table door; do
  $evaluate $scene straight --test paper --out results/paper_tasks.csv
done
for scene in box chair table; do
  $evaluate $scene network --test paper --out results/paper_tasks.csv
done
for scene in box chair table door; do
  $evaluate $scene paper --test paper --out results/paper_tasks.csv
done

# How much simulation does it take?
while read -r samples horizon; do
  $evaluate box network --tries 5 --samples $samples --horizon $horizon --out results/simulation.csv
done <<END
8 0.2
8 0.4
16 0.4
16 0.6
32 0.6
END
while read -r samples horizon; do
  $evaluate box small --tries 5 --samples $samples --horizon $horizon --out results/simulation.csv
done <<END
16 0.6
16 1.2
32 1.2
32 2.4
END

# How much play does it take?
for games in 10 30 100 300 600; do
  python -m mover.train box --games $games --practice 0 --out runs/box_$games.bin
  $evaluate box network --tries 5 --value runs/box_$games.bin --out results/games.csv
done

# What if the box is not what the planner thinks it is?
for weight in 0.5 2 3; do
  $evaluate box network --tries 5 --weight $weight --out results/surprise.csv
done
for grip in 0.5 1.5 2; do
  $evaluate box network --tries 5 --grip $grip --out results/surprise.csv
done

# The paper's planner with goals in eight directions
for scene in box chair table; do
  $evaluate $scene paper_fast --tries 3 --out results/directions.csv
done

python -m mover.figures
