#include "play.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <thread>

#include "pool.hpp"

namespace {

constexpr double kTooFar = 2.5;  // from the object
constexpr double kFallHeight = 0.6;

using Random = std::mt19937_64;

double between(Random& random, double low, double high) {
    return std::uniform_real_distribution<>(low, high)(random);
}

// What one robot feels like doing. Every now and then it changes its mind.
class Mood {
public:
    void walk(const Situation& now, Random& random, double* command) {
        const double x = now.object_x - now.x, y = now.object_y - now.y;
        if (left_ <= 0) change(std::hypot(x, y) > kTooFar, random);
        left_ -= kDecisionTime;
        std::copy_n(speed_, 3, command);
        if (somewhere_) {  // turn towards that point on the way
            const double off = std::atan2(y + beside_[1], x + beside_[0]) - now.heading;
            command[0] *= std::max(0.0, std::cos(off));
            command[2] = std::clamp(2 * std::remainder(off, 2 * mjPI), -1.0, 1.0);
        }
    }

private:
    void change(bool too_far, Random& random) {
        left_ = between(random, 0.4, 2.5);
        const double choice = too_far ? 0 : between(random, 0, 1);
        somewhere_ = choice < 0.7;
        if (somewhere_) {  // a point on the object, or one around it
            const double reach = choice < 0.4 ? 0.6 : 1.6;
            for (double& b : beside_) b = between(random, -reach, reach);
            speed_[0] = between(random, 0.2, 0.8);
            speed_[1] = between(random, -0.2, 0.2);
        } else {
            speed_[0] = between(random, -0.4, 0.8);
            speed_[1] = between(random, -0.5, 0.5);
            speed_[2] = between(random, -1.0, 1.0);
        }
    }

    double left_ = 0;  // seconds until it changes its mind
    bool somewhere_ = false;
    double speed_[3] = {0, 0, 0}, beside_[2] = {0, 0};
};

class Game {
public:
    Game(const mjModel* model, const Walker& walker, const PlaySettings& settings)
        : model_(model), walker_(walker), settings_(settings), seen_(walker.inputs()) {
        for (int r = 0; r < kLanes; ++r) robots_.emplace_back(mj_makeData(model));
    }

    void play(const std::vector<double>& start, int seed, Situation* out) {
        Random random(seed);
        const auto begin = [&] {
            for (int r = 0; r < kLanes; ++r) {
                const double *qpos = start.data(), *qvel = qpos + model_->nq;
                mj_resetData(model_, robots_[r].get());
                mju_copy(robots_[r]->qpos, qpos, model_->nq);
                mju_copy(robots_[r]->qvel, qvel, model_->nv);
                std::copy_n(qvel + model_->nv, kJoints, last_[r].begin());
            }
        };
        begin();
        for (int round = 0; round < settings_.rounds; ++round) {
            play_round(random, out);
            out += kLanes * settings_.looks();
            const int next = pick(random);
            if (next < 0) begin();
            if (next >= 0) go_on_from(next);
        }
    }

private:
    void play_round(Random& random, Situation* out) {
        const double step = model_->opt.timestep;
        const int steps = static_cast<int>(std::lround(kDecisionTime / step));
        const int decisions = static_cast<int>(std::lround(settings_.look_every / kDecisionTime));
        const int looks = settings_.looks();
        Mood moods[kLanes];
        double commands[kLanes][3] = {};
        Lanes action[kJoints];
        for (int r = 0; r < kLanes; ++r) {
            fell_[r] = false;
            out[r * looks] = look_at(*robots_[r]);
        }
        for (int d = 0; d < (looks - 1) * decisions; ++d) {
            for (int r = 0; r < kLanes; ++r) {
                moods[r].walk(look_at(*robots_[r]), random, commands[r]);
                walker_.look(*robots_[r], Command::from(commands[r], 3), last_[r], seen_.data(), r);
            }
            walker_.decide(seen_.data(), action);
            for (int r = 0; r < kLanes; ++r) {
                mjData& robot = *robots_[r];
                if (!fell_[r]) {
                    walker_.move(action, r, Command::from(commands[r], 3), robot, last_[r]);
                    for (int s = 0; s < steps; ++s) mj_step(model_, &robot);
                    fell_[r] = robot.qpos[2] < kFallHeight || robot.warning[mjWARN_BADQACC].number;
                }
                if ((d + 1) % decisions) continue;
                Situation& now = out[r * looks + (d + 1) / decisions];
                now = look_at(robot);
                if (fell_[r]) now.height = std::min(now.height, kFallHeight - 0.1);
            }
        }
    }

    // One of those who still stand, or -1.
    int pick(Random& random) const {
        std::vector<int> standing;
        for (int r = 0; r < kLanes; ++r)
            if (!fell_[r]) standing.push_back(r);
        if (standing.empty()) return -1;
        return standing[std::uniform_int_distribution<std::size_t>(0, standing.size() - 1)(random)];
    }

    void go_on_from(int which) {
        for (int r = 0; r < kLanes; ++r) {
            if (r == which) continue;
            mj_copyData(robots_[r].get(), model_, robots_[which].get());
            last_[r] = last_[which];
        }
    }

    const mjModel* model_;
    const Walker& walker_;
    const PlaySettings& settings_;
    std::vector<Data> robots_;
    std::vector<Lanes> seen_;
    Action last_[kLanes] = {};
    bool fell_[kLanes] = {};
};

}  // namespace

int PlaySettings::looks() const {
    return static_cast<int>(std::lround(ahead / look_every)) + 1;
}

std::vector<Situation> play(const Scene& scene, const Walker& walker,
                            const std::vector<std::vector<double>>& starts,
                            const PlaySettings& settings) {
    const std::size_t size = settings.rounds * kLanes * settings.looks();
    std::vector<Situation> all(starts.size() * size);
    Pool pool(settings.threads > 0 ? settings.threads
                                   : std::max(1u, std::thread::hardware_concurrency()));
    pool.run(static_cast<int>(starts.size()), [&](int i) {
        Game(scene.planning(), walker, settings).play(starts[i], settings.seed + i, &all[i * size]);
    });
    return all;
}
