# Design notes

Why the project looks the way it does, with the numbers behind each choice. All times are for two
cores of an ordinary processor.

## Mistakes in the original code

I found these in [Sumo](https://github.com/rai-opensource/sumo) at commit 4cea4e4, in the parts for
the G1.

**The turning speed is rotated twice.** The walking policy wants to know how fast the robot turns,
seen from the robot. MuJoCo already stores it that way (`qvel[3:6]` of a free joint), but
`g1_rollout.cpp` rotates it once more, in two places. As long as the robot faces along the world's x
axis, that changes nothing. I ran Sumo's own compiled code 25 times for 10 s in each of three
directions:

| The robot faces | Fell, original code | Fell, with the mistake fixed |
|---|---|---|
| ahead | 5 of 25 | 0 of 25 |
| to the left | 5 of 25 | 0 of 25 |
| backwards | 24 of 25 | 0 of 25 |

The five falls in the first two rows are the runs in which the robot had to turn. In the paper's
tasks the robot always faces ahead, so it is easy to miss.

**The hand is measured from the wrong place.** A small cost pulls a hand towards the object. The
code takes `trace_left_palm` for the way from the palm to the object, but it is the palm's position
in the world. So the hand is pulled towards the world's origin, which happens to be the goal.

**Upright is not upright.** For the box and the table, the cost for tipping over looks at the
object's y axis instead of its z axis. It is highest when the object stands straight, and gets lower
when it tips to its side.

The planner here uses the paper's costs with these things put right.

## The simulation

**Eight robots at once.** Every future needs the walking policy 50 times a second. Eight robots
share one pass through the network, one in each lane of the processor's vector registers. That takes
7 to 9 microseconds for each robot, compared with 35 for ONNX Runtime with one robot at a time.

**A cheaper copy for planning.** The planner does not simulate the same scene as the world. In its
copy, each foot stands on two capsules instead of seven, friction is a pyramid instead of a cone,
and a time step takes 10 ms instead of 5. One simulated second costs 5 ms instead of 19. After one
second of pushing, the robot in the copy is 1 to 3 cm off, and the object 2.5 to 4 cm. When I looked
at 16 moments shortly before a fall, the copy had seen every one of the falls coming.

**The policy decides 50 times a second.** That is how mjlab trained it. The original code asks it
200 times a second.

## The value network

**It counts seconds.** The network answers one question: how long until the object is at its goal?
Seconds count less the further away they are (waiting 5 s costs 4.4, 20 s cost 12.6, never costs
20), so that "never" is a number too.

**It sees the scene from the object.** The way to the goal always points ahead. So a goal in the
north and a goal in the south are the same problem, and with a mirror, everything counts twice.

**Playing instead of planning.** The first version learned from robots that were already planning.
That made 4 seconds of experience for each second of computing. Robots that only walk around and
bump into the box make about 400. They get nothing done on purpose, but wherever the box ends up,
somebody could have wanted it there.

**The best of eight.** At first the network learned from single tries, with a method that trusts the
lucky ones more ("expectile regression"). It became far too hopeful: once it believed that something
was possible, it kept convincing itself. Now eight robots start from each moment, and each does
something else for 1.5 s. The best of them says what the moment is worth. That needs no luck, and
the network starts out believing that nothing works.

**Moments at the goal are left out.** At the goal the answer is 0, and 10 cm away from it, it can be
20. The network smeared this step over half a metre. The planner notices by itself when the job is
done, so the network never has to answer that.

**The arms are left alone.** With the table, the planner used to move the arms too, like in the
paper. The network cannot see the arms, so the planner waved them about, and the robot fell in 8 of
24 jobs. Now the walking policy moves the arms, and it does not fall any more.

**Practice where it hurts.** After the first games, the table still did not arrive in 5 of 40 jobs.
The robot got stuck in poses that hardly ever happened in the games, like leaning on the table top.
So the planner tries 60 jobs, robots play again from the moments it got into, and the network goes
on learning. After three rounds of that, all 40 tables arrive, in 6.1 s instead of 8.6 s.

**It learns quickly.** The box needs much less than the 600 games it gets. After 10 games, which
take a few seconds to simulate, 40 of 40 boxes already arrive, in 6.9 s instead of 5.7 s.

**Where it still gets stuck.** One of 240 jobs with goals in every direction failed. The chair
stopped 38 cm from the middle of its goal, 8 cm too far, and the robot stood 1.3 m away from it. The
network said that 4 seconds were left, and no place that the robot could reach within 0.6 seconds
was any better. More practice should fill such dents.

## The planner

**A small one is enough.** With the network, a plan consists of 16 futures of 0.6 s, ten times a
second. The paper uses 32 futures of 2.5 s, twenty times a second. That is 17 times as much
simulation.

**A future that is done is over.** When the object reaches the goal within a future, the planner
counts the seconds until then and stops there. When the robot falls, the future costs more than
never arriving.