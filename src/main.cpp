// The whole robot without Python: build/move box 135
//
// Pushes an object 1.5 m into a direction (in degrees, seen from the robot; 0 is straight ahead), in
// real time. Returns 0 if it got there.
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>

#include "episode.hpp"
#include "planner.hpp"
#include "scene.hpp"
#include "simulation.hpp"
#include "task.hpp"
#include "value.hpp"
#include "walker.hpp"

int main(int argc, char** argv) try {
    if (argc < 2) {
        std::printf(
            "usage: %s box|chair|table [direction in degrees] [folder with assets/ and models/]\n",
            argv[0]);
        return 2;
    }
    const std::string object = argv[1], folder = argc > 3 ? argv[3] : MOVER_HOME;
    const double direction = argc > 2 ? std::stod(argv[2]) * mjPI / 180 : 0;

    const Scene scene(folder + "/assets", object);
    const Walker walker(folder + "/models/walker.bin");
    const Value value(folder + "/models/" + object + ".bin");
    Simulation world(scene, walker);
    Task task(scene, walker);
    const double* start = world.data().qpos + 36;  // the object's
    const double x = start[0], y = start[1];
    task.set_goal(x + 1.5 * std::cos(direction), y + 1.5 * std::sin(direction));
    task.only_walk();

    Planner planner(scene, walker, task, PlannerSettings::small());
    planner.use(&value);
    EpisodeSettings settings;
    settings.plan_every = 0.1;
    const Episode episode = run_live(world, task, planner, settings);

    double sum = 0;
    for (double seconds : episode.planning) sum += seconds;
    std::printf("%s after %.1f s. %zu plans, %.0f ms each. At worst, the world was %.0f ms late.\n",
                episode.done   ? "Done"
                : episode.fell ? "Fell"
                               : "Gave up",
                episode.time, episode.planning.size(), 1000 * sum / episode.planning.size(),
                1000 * episode.behind);
    return episode.done ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 2;
}
