// What Python can use of the C++ side.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

#include "curve.hpp"
#include "episode.hpp"
#include "network.hpp"
#include "play.hpp"
#include "simulation.hpp"
#include "task.hpp"
#include "value.hpp"

namespace py = pybind11;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Numbers = std::vector<double>;

namespace {

// [robots, inputs] in, [robots, outputs] out.
py::array_t<float> run_network(const Network& network, const Floats& in) {
    if (in.ndim() != 2 || in.shape(1) != network.inputs())
        throw py::value_error("expected " + std::to_string(network.inputs()) + " inputs per robot");
    const auto robots = static_cast<int>(in.shape(0));
    py::array_t<float> out({robots, network.outputs()});
    auto x = in.unchecked<2>();
    auto y = out.mutable_unchecked<2>();
    std::vector<Lanes> seen(network.inputs()), answer(network.outputs());
    for (int first = 0; first < robots; first += kLanes) {
        const int count = std::min(kLanes, robots - first);
        for (int i = 0; i < network.inputs(); ++i)
            for (int lane = 0; lane < kLanes; ++lane)
                seen[i][lane] = lane < count ? x(first + lane, i) : 0.0f;
        network.run(seen.data(), answer.data());
        for (int o = 0; o < network.outputs(); ++o)
            for (int lane = 0; lane < count; ++lane) y(first + lane, o) = answer[o][lane];
    }
    return out;
}

std::string home;  // the folder with assets/ and models/, see mover/__init__.py

// Scenes and the walking policy never change, so everyone shares one copy.
const Scene& scene(const std::string& name) {
    static std::map<std::string, std::unique_ptr<Scene>> loaded;
    auto& s = loaded[name];
    if (!s) s = std::make_unique<Scene>(home + "/assets", name);
    return *s;
}

const Walker& walker() {
    static const Walker w(home + "/models/walker.bin");
    return w;
}

std::vector<std::pair<double, double>> ranges(const Task& task) {
    std::vector<std::pair<double, double>> all;
    for (const Knob& knob : task.knobs()) all.emplace_back(knob.low, knob.high);
    return all;
}

double cost(const Task& task, const Simulation& sim, const Numbers& command) {
    if (command.size() < 3) throw py::value_error("a command has at least 3 numbers");
    Numbers full = task.rest();  // arms that are not mentioned stay down
    std::copy_n(command.begin(), std::min(command.size(), full.size()), full.begin());
    return task.cost(sim.data(), full.data());
}

Action to_action(const std::vector<float>& numbers) {
    if (numbers.size() != kJoints) throw py::value_error("an action has 29 numbers");
    Action a;
    std::copy(numbers.begin(), numbers.end(), a.begin());
    return a;
}

void set_state(Simulation& sim, const Numbers& qpos, const Numbers& qvel,
               const std::vector<float>& last_action) {
    if (static_cast<int>(qpos.size()) != sim.model()->nq ||
        static_cast<int>(qvel.size()) != sim.model()->nv)
        throw py::value_error("the state has the wrong size");
    sim.set_state(qpos.data(), qvel.data(), to_action(last_action));
}

void walk(Simulation& sim, const Numbers& command, double seconds) {
    const Command c = Command::from(command.data(), static_cast<int>(command.size()));
    const long steps = std::lround(seconds / sim.model()->opt.timestep);
    for (long i = 0; i < steps; ++i) sim.step(c);
}

Shape to_shape(const std::string& name) {
    if (name == "linear") return Shape::linear;
    if (name == "cubic") return Shape::cubic;
    throw py::value_error("a curve is linear or cubic");
}

Curve make_curve(const std::vector<Numbers>& knots, double seconds, const std::string& kind) {
    Numbers values;
    for (const auto& knot : knots) values.insert(values.end(), knot.begin(), knot.end());
    const int width = knots.empty() ? 1 : static_cast<int>(knots[0].size());
    return Curve(values, width, seconds, to_shape(kind));
}

py::array_t<double> numbers(const double* values, int count) {
    return py::array_t<double>(count, values);
}

// A planner with its own task, so that Python does not have to keep both alive.
std::unique_ptr<Planner> make_planner(const Task& task, int samples, double horizon, int knots,
                                      const std::string& curve, int elites, double least_spread,
                                      double most_spread, int threads, int seed, bool keep_paths) {
    PlannerSettings settings;
    settings.samples = samples;
    settings.horizon = horizon;
    settings.knots = knots;
    settings.shape = to_shape(curve);
    settings.elites = elites;
    settings.least_spread = least_spread;
    settings.most_spread = most_spread;
    settings.threads = threads;
    settings.seed = seed;
    settings.keep_paths = keep_paths;
    return std::make_unique<Planner>(scene(task.scene()), walker(), task, settings);
}

void plan(Planner& planner, const Simulation& sim) {
    planner.plan(sim.data().time, sim.data().qpos, sim.data().qvel, sim.last_action());
}

py::array_t<double> play_games(const std::string& name, const std::vector<Numbers>& starts, int rounds,
                               double ahead, int threads, int seed) {
    const mjModel* model = scene(name).planning();
    for (const auto& start : starts)
        if (static_cast<int>(start.size()) != model->nq + model->nv + kJoints)
            throw py::value_error("every game starts from a state of its scene");
    PlaySettings settings;
    settings.rounds = rounds;
    settings.ahead = ahead;
    settings.threads = threads;
    settings.seed = seed;
    std::vector<Situation> all;
    {
        const Scene& where = scene(name);
        const Walker& who = walker();
        py::gil_scoped_release release;
        all = play(where, who, starts, settings);
    }
    const py::ssize_t shape[] = {static_cast<py::ssize_t>(starts.size()), rounds, kLanes,
                                 settings.looks(), Situation::kSize};
    return py::array_t<double>(shape, reinterpret_cast<const double*>(all.data()));
}

template <Episode (*kRun)(Simulation&, const Task&, Planner&, const EpisodeSettings&)>
Episode run_episode(Simulation& sim, const Task& task, Planner& planner, double limit, double plan_every,
                    bool record) {
    EpisodeSettings settings;
    settings.limit = limit;
    settings.plan_every = plan_every;
    settings.record = record;
    return kRun(sim, task, planner, settings);
}

double cost_from(const Value& value, const Numbers& situation, std::pair<double, double> goal) {
    if (situation.size() != Situation::kSize) throw py::value_error("a situation has 15 numbers");
    Situation s;
    std::copy(situation.begin(), situation.end(), &s.x);
    const double where[2] = {goal.first, goal.second};
    return value.cost(s, where);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    py::class_<Network>(m, "Network")
        .def(py::init([](const std::string& path, const std::string& name) {
                 return Network(load_weights(path), name);
             }),
             py::arg("path"), py::arg("name"))
        .def_property_readonly("inputs", &Network::inputs)
        .def_property_readonly("outputs", &Network::outputs)
        .def("run", &run_network, "One answer per row.");

    py::class_<Curve>(m, "Curve", "A command that changes over time.")
        .def(py::init(&make_curve), py::arg("knots"), py::arg("seconds"), py::arg("kind"))
        .def("at", [](const Curve& curve, double time) {
            Numbers out(curve.width());
            curve.at(time, out.data());
            return numbers(out.data(), curve.width());
        });

    m.def("set_home", [](const std::string& folder) { home = folder; });

    py::class_<Task>(m, "Task", "An object that has to go somewhere, or a door to walk through.")
        .def(py::init([](const std::string& name) { return Task(scene(name), walker()); }),
             py::arg("scene"))
        .def_property(
            "goal", [](const Task& t) { return std::make_pair(t.goal()[0], t.goal()[1]); },
            [](Task& t, std::pair<double, double> goal) { t.set_goal(goal.first, goal.second); })
        .def_property_readonly("symmetry", &Task::symmetry)
        .def_property_readonly("axis", &Task::axis)
        .def_property_readonly("scene", &Task::scene)
        .def("set_speed_limits", &Task::set_speed_limits, py::arg("backward"), py::arg("forward"),
             py::arg("sideways"), py::arg("turning"))
        .def("only_walk", &Task::only_walk, "Leave the arms to the walking policy.")
        .def_property_readonly("knobs", &ranges, "Lowest and highest value of every number.")
        .def("done", [](const Task& t, const Simulation& sim) { return t.done(sim.data()); })
        .def("cost", &cost, py::arg("simulation"), py::arg("command"), "Of one moment.");

    m.def(
        "situation",
        [](const Simulation& sim) { return numbers(look_at(sim.data()).data(), Situation::kSize); },
        "The 15 numbers that the value network is told about, see src/value.hpp.");

    py::class_<Value>(m, "Value", "How long it will take until the object is at its goal.")
        .def(py::init<const std::string&>(), py::arg("file"))
        .def("cost", &cost_from, py::arg("situation"), py::arg("goal"),
             "Of the time until the object is at its goal: what the network says.")
        .def(
            "seconds_left",
            [](const Value& v, const Numbers& s, std::pair<double, double> goal) {
                return in_seconds(cost_from(v, s, goal));
            },
            py::arg("situation"), py::arg("goal"), "The same in seconds.");

    py::class_<Planner>(m, "Planner", "Simulates many short futures and follows the best ones.")
        .def(py::init(&make_planner), py::arg("task"), py::kw_only(), py::arg("samples") = 32,
             py::arg("horizon") = 2.5, py::arg("knots") = 4, py::arg("curve") = "cubic",
             py::arg("elites") = 3, py::arg("least_spread") = 0.0, py::arg("most_spread") = 0.0,
             py::arg("threads") = 0, py::arg("seed") = 0, py::arg("keep_paths") = false,
             py::keep_alive<1, 2>())
        .def("use", &Planner::use, py::arg("value"), py::keep_alive<1, 2>(),
             "Look for futures after which the job will be done soon, says this value network.")
        .def("reset", &Planner::reset)
        .def("plan", &plan, py::arg("simulation"), py::call_guard<py::gil_scoped_release>())
        .def("command",
             [](const Planner& p, double time) {
                 Numbers out(p.width());
                 p.command(time, out.data());
                 return out;
             })
        .def_property_readonly("scores", &Planner::scores, "Of the last futures. Low is good.")
        .def_property_readonly(
            "paths",
            [](const Planner& p) {
                const py::ssize_t shape[] = {p.settings().samples, p.moments(), 4};
                return py::array_t<double>(shape, p.paths().data());
            },
            "Robot x, y and object x, y every 0.1 s, for every future.");

    const PlannerSettings small = PlannerSettings::small();
    m.attr("SMALL") = py::dict(
        py::arg("samples") = small.samples, py::arg("horizon") = small.horizon,
        py::arg("knots") = small.knots, py::arg("curve") = "linear", py::arg("elites") = small.elites,
        py::arg("least_spread") = small.least_spread, py::arg("most_spread") = small.most_spread);

    py::class_<Simulation>(m, "Simulation", "One robot in one scene, doing as it is told.")
        .def(
            py::init([](const std::string& name, bool planning, double weight, double grip) {
                return std::make_unique<Simulation>(scene(name), walker(), planning,
                                                    Surprise{weight, grip});
            }),
            py::arg("scene"), py::arg("planning") = false, py::arg("weight") = 1.0,
            py::arg("grip") = 1.0,
            "planning: the cheaper copy that the planner uses. weight, grip: how many times as heavy or "
            "as rough the object is as the planner thinks.")
        .def("reset", &Simulation::reset)
        .def("set_state", &set_state, py::arg("qpos"), py::arg("qvel"),
             py::arg("last_action") = std::vector<float>(kJoints))
        .def("follow", &Simulation::follow, py::arg("other"),
             "Go on from where another simulation of the same scene is.")
        .def("walk", &walk, py::arg("command"), py::arg("seconds"),
             "command: forward and left (m/s), turning (rad/s), then 4 or 8 arm joints if you want.")
        .def_property_readonly("time", [](const Simulation& s) { return s.data().time; })
        .def_property_readonly("step", [](const Simulation& s) { return s.model()->opt.timestep; })
        .def_property_readonly("touching", &Simulation::touching,
                               "The object, with any part of the robot.")
        .def_property_readonly("shapes", [](const Simulation& s) { return s.model()->ngeom; })
        .def_property_readonly("qpos",
                               [](const Simulation& s) { return numbers(s.data().qpos, s.model()->nq); })
        .def_property_readonly("qvel",
                               [](const Simulation& s) { return numbers(s.data().qvel, s.model()->nv); })
        .def_property_readonly("last_action",
                               [](const Simulation& s) {
                                   return std::vector<float>(s.last_action().begin(),
                                                             s.last_action().end());
                               })
        .def_property_readonly(
            "state",
            [](const Simulation& s) {
                const auto all = s.state();
                return numbers(all.data(), static_cast<int>(all.size()));
            },
            "qpos, qvel and the last action, one after the other: all that counts for what comes next.");

    py::class_<Episode>(m, "Episode", "How one try at a job went.")
        .def_readonly("done", &Episode::done)
        .def_readonly("fell", &Episode::fell)
        .def_readonly("time", &Episode::time, "Seconds until it ended.")
        .def_readonly("planning", &Episode::planning, "Seconds that every plan took.")
        .def_property_readonly(
            "states",
            [](const Episode& e) {
                const auto count = static_cast<py::ssize_t>(e.states.size());
                const auto size = static_cast<py::ssize_t>(count ? e.states[0].size() : 0);
                py::array_t<double> all({count, size});
                for (py::ssize_t i = 0; i < count; ++i)
                    std::copy(e.states[i].begin(), e.states[i].end(), all.mutable_data(i, 0));
                return all;
            },
            "Every 20 ms, if they were recorded. See Simulation.state.")
        .def_readonly("behind", &Episode::behind, "In real time: how late the world was at worst.");

    m.def("play", &play_games, py::arg("scene"), py::arg("starts"), py::kw_only(),
          py::arg("rounds") = 20, py::arg("ahead") = 1.5, py::arg("threads") = 0, py::arg("seed") = 0,
          "Let robots walk around and bump into the object. In every round eight of them start from the "
          "same moment, and then all go on from where one of them ended up. Returns their situations "
          "every 0.1 s: [game, round, robot, moment, number].");

    m.def("run", &run_episode<&run>, py::arg("simulation"), py::arg("task"), py::arg("planner"),
          py::kw_only(), py::arg("limit") = 30.0, py::arg("plan_every") = 0.05,
          py::arg("record") = false, py::call_guard<py::gil_scoped_release>(),
          "Plan and walk until the job is done. The world stands still while the planner thinks.");
    m.def("run_live", &run_episode<&run_live>, py::arg("simulation"), py::arg("task"),
          py::arg("planner"), py::kw_only(), py::arg("limit") = 30.0, py::arg("plan_every") = 0.05,
          py::arg("record") = false, py::call_guard<py::gil_scoped_release>(),
          "The same in real time, like on a robot: the world goes on while the planner thinks.");
}
