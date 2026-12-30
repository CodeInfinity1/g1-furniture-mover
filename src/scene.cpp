#include "scene.hpp"

#include <regex>
#include <stdexcept>

namespace {

struct FreeSpec {
    void operator()(mjSpec* s) const { mj_deleteSpec(s); }
};
using Spec = std::unique_ptr<mjSpec, FreeSpec>;

// Deletes every element of a type that `unwanted` picks.
template <class Pick>
void remove(mjSpec* spec, mjtObj type, Pick unwanted) {
    for (mjsElement* e = mjs_firstElement(spec, type); e;) {
        mjsElement* next = mjs_nextElement(spec, e);
        if (unwanted(e)) mjs_delete(spec, e);
        e = next;
    }
}

bool only_for_show(mjsElement* e) {
    const mjsGeom* g = mjs_asGeom(e);
    return g->contype == 0 && g->conaffinity == 0;
}

// Every foot stands on seven narrow capsules. The planner keeps the two along its sides.
bool spare_foot_capsule(mjsElement* e) {
    static const std::regex spare("(left|right)_foot[13457]_collision");
    return std::regex_match(mjs_getString(mjs_getName(e)), spare);
}

Model compile(mjSpec* spec, const std::string& name) {
    Model model(mj_compile(spec, nullptr));
    if (!model) throw std::runtime_error(name + ": " + mjs_getError(spec));
    return model;
}

}  // namespace

Scene::Scene(const std::string& folder, const std::string& name) : name_(name) {
    const std::string file = folder + "/" + name + ".xml";
    char error[1000] = "";
    Spec spec(mj_parseXML(file.c_str(), nullptr, error, sizeof error));
    if (!spec) throw std::runtime_error("cannot open " + file + ": " + error);

    // Shapes that are only there to look at would cost time and need extra files.
    remove(spec.get(), mjOBJ_GEOM, only_for_show);
    remove(spec.get(), mjOBJ_MESH,
           [&](mjsElement* e) { return mjs_getString(mjs_asMesh(e)->file)[0] != '\0'; });
    world_ = compile(spec.get(), name);

    // The cheaper copy: fewer contacts, simpler friction, and steps that are twice as long. Implicit
    // integration keeps the joints stable with those.
    remove(spec.get(), mjOBJ_GEOM, spare_foot_capsule);
    spec->option.cone = mjCONE_PYRAMIDAL;
    spec->option.impratio = 1;
    spec->option.integrator = mjINT_IMPLICITFAST;
    spec->option.timestep = 2 * world_->opt.timestep;
    planning_ = compile(spec.get(), name);

    left_palm_ = mj_name2id(world_.get(), mjOBJ_SITE, "left_palm");
    right_palm_ = mj_name2id(world_.get(), mjOBJ_SITE, "right_palm");
    handle_ = mj_name2id(world_.get(), mjOBJ_SITE, "handle");
}
