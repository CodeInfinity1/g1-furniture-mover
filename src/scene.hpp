// One robot and one object (or a door), in two versions: the world, and a cheaper copy of it that the
// planner can simulate many times a second.
#pragma once

#include <mujoco/mujoco.h>

#include <memory>
#include <string>

struct FreeModel {
    void operator()(mjModel* m) const { mj_deleteModel(m); }
};
struct FreeData {
    void operator()(mjData* d) const { mj_deleteData(d); }
};
using Model = std::unique_ptr<mjModel, FreeModel>;
using Data = std::unique_ptr<mjData, FreeData>;

class Scene {
public:
    // folder: where the scene files are. name: box, chair, table or door.
    Scene(const std::string& folder, const std::string& name);

    const std::string& name() const { return name_; }
    const mjModel* world() const { return world_.get(); }
    const mjModel* planning() const { return planning_.get(); }

    // Both versions have the same state, so these numbers count for both.
    int left_palm() const { return left_palm_; }
    int right_palm() const { return right_palm_; }
    int handle() const { return handle_; }  // of the door, -1 without one

private:
    std::string name_;
    Model world_, planning_;
    int left_palm_, right_palm_, handle_;
};
