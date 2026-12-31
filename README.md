# G1 furniture mover

![The robot pushes the box to one goal after another and walks around it in between](docs/box.gif)

A Unitree G1 humanoid walks around a box, a chair or a table and pushes it wherever you want, in the
MuJoCo simulator. It plans while it walks, on two cores of an ordinary processor. (Green: the goal.
Blue: where the robot could go next. White: where the box would go.)

The starting point is [Sumo](https://arxiv.org/abs/2604.08508), a paper by the RAI Institute, MIT
and Cornell. Sumo takes a walking policy that was trained with reinforcement learning and never
changes it. A planner on top tells the policy where to walk: 20 times a second it simulates 32
possible futures of 2.5 seconds each, and follows the best ones. This project rebuilds that for the
G1 from scratch in C++, repeats the paper's results, and works on four problems:

| Problem | Solution | Result |
|---|---|---|
| Because of a mistake in the code, the robot falls when it turns around. | Find the mistake and leave it out. | Facing backwards, 0 of 25 fall instead of 24. |
| The test is easy: the goal is always straight ahead. | Goals in eight directions. | The paper's planner gets 43% of the objects there. |
| One plan takes 1.7 s on two cores. It should take 0.05 s. | A planner that simulates eight robots at once. | The same plan takes 0.24 s, and the smaller ones that are enough with the network 0.024 s. |
| The planner looks 2.5 s ahead. It cannot see that walking around the object will pay off. | A small network, trained with PyTorch, that knows how many seconds are left. | 239 of 240 get there, in real time and with 17 times less simulation. |

## Results

### Goals in every direction

The object stands in front of the robot and is turned in a random way. It has to go 1.5 m into one
of eight directions within 30 seconds. The numbers are percentages of the jobs that got done.

![Which goals does the robot reach?](docs/directions.png)

Here both robots have to bring the box to the left:

![The paper's planner gets stuck on the wrong side of the box, the value network walks around it](docs/side_by_side.gif)

To push it there, the robot first has to walk to the other side. That brings the box no closer to
the goal for the first few seconds, so the paper's planner sees no reason to do it. The network has
learned that it pays off. This is what it says about a robot that stands somewhere around the box:

![Seconds until the job is done, for every place around the box](docs/map.png)

So a plan does not have to reach the goal any more. It only has to reach a place with less time
left. That is why looking 0.6 seconds ahead is enough.

With the table, the paper's planner is much better than with the box. There it may move the arms
too, and it found out that it can pull the table along with its hands. With the network, the robot
only pushes.

![The robot brings a chair and a table to a goal behind it](docs/chair_and_table.gif)

### The paper's own four tasks

The object is in front of the robot and has to go straight ahead. Jobs done, and how long they took:

| | The paper | My rebuild, with the same settings | No planner, just walking straight | With the value network |
|---|---|---|---|---|
| Box | 9 of 10, 11.8 s | 10 of 10, 10.7 s | 4 of 10 | 10 of 10, 2.7 s |
| Chair | 10 of 10, 6.9 s | 10 of 10, 6.2 s | 1 of 10 | 10 of 10, 3.1 s |
| Table | 8 of 10, 4.9 s | 8 of 10, 2.7 s | 5 of 10 | 10 of 10, 3.9 s |
| Door | 10 of 10, 4.7 s | 10 of 10, 5.0 s | 9 of 10 | |

My rebuild also leaves out two mistakes in the costs, see the [design notes](docs/notes.md). With the
network, the robot is allowed to walk faster (0.8 instead of 0.25 m/s), so only the number of jobs
can be compared, not the seconds. There is no network for the door.

### How much simulation does it take?

![Jobs done with more and more simulation](docs/simulation.png)

With the paper's costs, it hardly matters how much is simulated: the box arrives when the goal is
straight ahead, and almost never otherwise. With the network, a hundredth of the paper's simulation
(16 seconds of robot per second, on the left) already gets 35 of 40 boxes to their goals, though
slowly. Everything else on this page uses 96: then all 40 arrive, after 5.6 seconds on average.

### In real time

So far, the world stood still while the robot was thinking. On a real robot it does not. So in this
test the world goes on by the clock, and the planner works in another thread with what it saw last.
All 72 jobs got done (3 in each direction for each object). A plan takes 24 ms, and one is made
every 100 ms.

### What if the box is not what the planner thinks it is?

The planner always believes in a box of 10 kg. If the real one is different, it has to notice while
it pushes:

| The box is really | Jobs done | Time |
|---|---|---|
| as expected | 40 of 40 | 5.6 s |
| half as heavy | 40 of 40 | 4.8 s |
| twice as heavy | 25 of 40 | 16.6 s |
| three times as heavy | 0 of 40 | |
| half as rough on the floor | 39 of 40 | 5.2 s |
| 1.5 times as rough | 40 of 40 | 8.9 s |
| twice as rough | 34 of 40 | 18.7 s |

Three times as heavy is more than this robot can push: even when it walks straight into the box at
full speed for 6 seconds, the box only moves 4 cm.

## How it works

```mermaid
flowchart LR
  plan["16 variations<br>of the plan"] --> simulate["simulate 0.6 s of each,<br>eight robots at once"]
  simulate --> value["<b>value network</b><br>how many seconds are left?"]
  value --> best["the best four<br>make the new plan"]
  best --> plan
  best -- "walk this way" --> policy["walking policy<br>(never changes)"] --> robot["robot"]
```

**The planner** is written in C++ and calls MuJoCo directly. It simulates a cheaper copy of the
scene, and eight robots share every pass through the walking policy, one in each lane of the
processor's vector registers.

**The value network** has two hidden layers with 128 neurons. PyTorch trains it, and C++ runs it. It
learns in three steps, for one object at a time:

| Step | What happens | Time |
|---|---|---|
| 1. Play | 4,800 robots walk around at random and bump into the object, for 40 hours of robot time. | 6 min |
| 2. Learn | Wherever the object ended up, somebody could have wanted it there. From every moment, eight robots tried something else, and the best one says how long it takes. | 3 min |
| 3. Practise | The planner tries 60 jobs with the network. Robots play again from the moments it got into, and the network goes on learning. Three times. | 9 min |

The times are for two processor cores and no graphics card.

## Limits

- Everything happens in simulation. It has never run on a real robot.
- The robot is told exactly where it is and where the object is. A real one would have to work that
  out from its cameras.
- Only the place counts. The object may arrive turned in any way.
- Every object needs a network of its own, and the planner has to know its shape.
- There is nothing else in the room. The network knows nothing about walls or other furniture.

The [design notes](docs/notes.md) explain the main choices and what went wrong on the way.

## Run it

It needs a C++ compiler and Python 3.11 or newer. On Linux, add `--extra-index-url
https://download.pytorch.org/whl/cpu` to the first line to get the small PyTorch without GPU support.

```bash
pip install -e ".[dev]"
python -m mover.evaluate box network                     # 80 jobs, in eight directions
python -m mover.film chair --direction 135 --out film.mp4
python -m pytest
```

Watch it live and move the goal with the arrow keys while the robot is working:

```bash
python -m mover.watch box      # on a Mac: mjpython -m mover.watch box
```

Train a network of your own (about 20 minutes), or repeat every experiment on this page (about five
hours):

```bash
python -m mover.train box --out my_box.bin
scripts/experiments.sh
```

### Without Python

The whole robot, with both networks, also runs as a C++ program:

```bash
cmake -S . -B build && cmake --build build
build/move table 135     # degrees
```

Everything was tested on Linux with Python 3.13, MuJoCo 4.2, PyTorch 2.16, GCC and Clang.

## Where things are

| | |
|---|---|
| `src/planner.cpp`, `curve.cpp`, `pool.cpp` | the planner: many short futures on several threads |
| `src/network.cpp`, `lanes.hpp` | trained networks for eight robots at once |
| `src/walker.cpp`, `scene.cpp`, `simulation.cpp` | the walking policy, the scenes and their cheaper copies |
| `src/task.cpp`, `value.cpp` | what a good future is: the paper's costs, and the value network |
| `src/play.cpp`, `episode.cpp`, `main.cpp` | robots that play, robots that work, and the program `move` |
| `src/python.cpp` | what Python can use of all that |
| `mover/learn.py`, `features.py`, `train.py` | how the network learns, in PyTorch |
| `mover/starts.py`, `evaluate.py`, `figures.py` | the experiments; their numbers are in `results/` |
| `mover/film.py`, `watch.py` | films, and the live view |
| `tools/` | how the robot, the chair and the walking policy were imported from Sumo |

## Credits

- **The idea, the four tasks and their costs:** [Sumo: Dynamic and Generalizable Whole-Body
  Loco-Manipulation](https://arxiv.org/abs/2604.08508) by John Z. Zhang and others, and [their
  code](https://github.com/rai-opensource/sumo). The planner here is written from scratch. The
  scenes have the same sizes, weights and friction as theirs.
- **The walking policy:** comes with Sumo and was trained with
  [mjlab](https://github.com/mujocolab/mjlab).
- **The robot model:** Unitree's G1, the way it is in mjlab. All licenses are in `assets/licenses`.
- **Ideas behind the value network:** a value function at the end of a short plan ([Plan Online,
  Learn Offline](https://arxiv.org/abs/1811.01848)), goals in hindsight ([Hindsight Experience
  Replay](https://arxiv.org/abs/1707.01495)), and practising where the robot really gets to
  ([DAgger](https://arxiv.org/abs/1011.0686)).