#include "play.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace {

constexpr double kTooFar = 2.8;  // from the object
constexpr double kFallHeight = 0.6;

double between(std::mt19937_64& random, double low, double high) {
    return std::uniform_real_distribution<>(low, high)(random);
}

// What one robot feels like doing. Every now and then it changes its mind.
class Mood {
public:
    explicit Mood(int seed) : random_(seed) {}

    void walk(const Situation& now, double* command) {
        const double x = now.object_x - now.x, y = now.object_y - now.y;
        const bool too_far = std::hypot(x, y) > kTooFar;
        if (now_ >= until_ || (too_far && !at_object_)) change(too_far);
        now_ += kDecisionTime;
        if (!at_object_) {
            std::copy_n(speed_, 3, command);
            return;
        }
        // Walk to a point somewhere on the object, and turn towards it on the way.
        const double off =
            std::remainder(std::atan2(y + aside_[1], x + aside_[0]) - now.heading, 2 * mjPI);
        command[0] = speed_[0] * std::max(0.0, std::cos(off));
        command[1] = speed_[1];
        command[2] = std::clamp(2 * off, -1.0, 1.0);
    }

private:
    void change(bool too_far) {
        until_ = now_ + between(random_, 0.4, 2.5);
        at_object_ = too_far || between(random_, 0, 1) < 0.6;
        if (at_object_) {
            for (double& a : aside_) a = between(random_, -0.6, 0.6);
            speed_[0] = between(random_, 0.2, 0.8);
            speed_[1] = between(random_, -0.2, 0.2);
        } else {
            speed_[0] = between(random_, -0.4, 0.8);
            speed_[1] = between(random_, -0.5, 0.5);
            speed_[2] = between(random_, -1.0, 1.0);
        }
    }

    std::mt19937_64 random_;
    double now_ = 0, until_ = 0;
    bool at_object_ = false;
    double speed_[3] = {0, 0, 0}, aside_[2] = {0, 0};
};

}  // namespace

std::vector<std::vector<Situation>> play(const Scene& scene, const Walker& walker,
                                         const std::vector<std::vector<double>>& starts,
                                         const PlaySettings& settings) {
    const mjModel* model = scene.planning();
    const int steps_per_decision = static_cast<int>(std::lround(kDecisionTime / model->opt.timestep));
    const int decisions = static_cast<int>(std::lround(settings.seconds / kDecisionTime));
    const int decisions_per_look = static_cast<int>(std::lround(settings.look_every / kDecisionTime));

    std::vector<std::vector<Situation>> stories(starts.size());
    std::vector<Data> data;
    for (int lane = 0; lane < kLanes; ++lane) data.emplace_back(mj_makeData(model));

    for (std::size_t first = 0; first < starts.size(); first += kLanes) {
        const int count = static_cast<int>(std::min<std::size_t>(kLanes, starts.size() - first));
        std::vector<Mood> moods;
        std::vector<Action> last(count, Action{});
        std::vector<char> fell(count, false);
        for (int r = 0; r < count; ++r) {
            mj_resetData(model, data[r].get());
            mju_copy(data[r]->qpos, starts[first + r].data(), model->nq);
            moods.emplace_back(settings.seed + static_cast<int>(first) + r);
            stories[first + r].push_back(look_at(*data[r]));
        }

        std::vector<Lanes> seen(walker.inputs());
        Lanes action[kJoints];
        double commands[kLanes][3] = {};
        for (int d = 1; d <= decisions; ++d) {
            for (int r = 0; r < count; ++r) {
                if (!fell[r]) moods[r].walk(look_at(*data[r]), commands[r]);
                walker.look(*data[r], Command::from(commands[r], 3), last[r], seen.data(), r);
            }
            walker.decide(seen.data(), action);
            for (int r = 0; r < count; ++r) {
                if (fell[r]) continue;
                walker.move(action, r, Command::from(commands[r], 3), *data[r], last[r]);
                for (int s = 0; s < steps_per_decision; ++s) mj_step(model, data[r].get());
                fell[r] = data[r]->qpos[2] < kFallHeight || data[r]->warning[mjWARN_BADQACC].number;
                if (fell[r] || d % decisions_per_look == 0)
                    stories[first + r].push_back(look_at(*data[r]));
            }
        }
    }
    return stories;
}
