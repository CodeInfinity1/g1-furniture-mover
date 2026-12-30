"""Films a robot at work: python -m mover.film box --direction 135 --out film.mp4

With several planners, each of them does the same job, side by side. The lines on the floor are the
futures that the planner has just simulated: where the robot would go (blue), and where the object
would go (orange). The brighter ones are better.
"""

import argparse
from itertools import zip_longest
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mover import HOME
from mover.evaluate import PLANNERS, make_planner
from mover.starts import around, like_the_paper

TICK = 0.02  # seconds
FRAMES_PER_SECOND = 25
AFTER = 1.0  # seconds to keep filming when the job is done
BLUE, ORANGE, GREEN = (0.10, 0.45, 0.95), (0.98, 0.50, 0.10), (0.15, 0.65, 0.35)


def work(sim, task, planner, plan_every, limit):
    """Like mover.run, but yields what there is to see at every frame."""
    paths = scores = None
    done_at = None
    for tick in range(round((limit + AFTER) / TICK)):
        if done_at is None and tick % round(plan_every / TICK) == 0:
            planner.plan(sim)
            paths, scores = planner.paths, np.array(planner.scores)
        if tick % round(1 / FRAMES_PER_SECOND / TICK) == 0:
            yield {
                "qpos": sim.qpos,
                "paths": paths,
                "scores": scores,
                "time": sim.time,
                "done": done_at,
            }
        if done_at is None and (task.done(sim) or sim.time >= limit):
            done_at, paths = sim.time if task.done(sim) else np.inf, None
        if done_at is not None and sim.time > min(done_at, limit) + AFTER:
            return
        sim.walk(planner.command(sim.time) if done_at is None else [0, 0, 0], TICK)


def studio(scene):
    """The scene with a nicer floor and better light."""
    spec = mujoco.MjSpec.from_file(str(HOME / "assets" / f"{scene}.xml"))
    tiles, floor = spec.texture("groundplane"), spec.material("groundplane")
    tiles.rgb1, tiles.rgb2, tiles.markrgb = [0.80] * 3, [0.77] * 3, [0.68] * 3
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
    floor.texrepeat, floor.reflectance = [1, 1], 0
    spec.material("silver").rgba = [0.86, 0.88, 0.90, 1]
    for light in spec.lights:
        spec.delete(light)
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-3, -3, 6], dir=[0.5, 0.35, -1],
        diffuse=[0.5] * 3, specular=[0.1] * 3, castshadow=True,
    )  # fmt: skip
    light = spec.visual.headlight
    light.ambient, light.diffuse, light.specular = [0.42] * 3, [0.32] * 3, [0.05] * 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080
    spec.visual.quality.shadowsize, spec.visual.map.shadowclip = 4096, 3
    sky = spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=32, height=192
    )
    sky.builtin, sky.rgb1, sky.rgb2 = mujoco.mjtBuiltin.mjBUILTIN_FLAT, [0.97] * 3, [0.97] * 3
    return spec.compile()


class Camera:
    def __init__(self, scene, goal, size, view, title=""):
        self.model = studio(scene)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, size[1], size[0])
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = view["lookat"]
        self.view.distance, self.view.azimuth, self.view.elevation = (
            view["distance"], view["azimuth"], view["elevation"],
        )  # fmt: skip
        self.goal, self.title, self.has_object = goal, title, scene != "door"
        self.font = ImageFont.truetype(str(font_file()), max(13, size[1] // 22))
        self.margin = size[1] // 28

    def shoot(self, frame):
        self.data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.view)
        if self.has_object:
            self._mark_goal()
        if frame["paths"] is not None:
            self._draw_futures(frame["paths"], frame["scores"])
        picture = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(picture)
        done = frame["done"]
        if done is None:
            text = f"{frame['time']:.1f} s"
        else:
            text = f"done after {done:.1f} s" if np.isfinite(done) else "time is up"
        draw.text((self.margin, self.margin), self.title, (25, 25, 25), self.font)
        width = draw.textlength(text, self.font)
        draw.text((picture.width - self.margin - width, self.margin), text, (25, 25, 25), self.font)
        return np.asarray(picture)

    def _add(self, kind, rgba):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return None
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.float32(rgba)
        )
        scene.ngeom += 1
        return geom

    def _mark_goal(self):
        geom = self._add(mujoco.mjtGeom.mjGEOM_BOX, (*GREEN, 0.45))
        geom.pos[:], geom.size[:] = (*self.goal, 0.003), (0.3, 0.3, 0.002)
        geom.emission = 0.4

    def _draw_futures(self, paths, scores):
        order = np.argsort(-scores)  # the best one is drawn last, on top
        for rank, future in enumerate(order):
            good = (rank + 1) / len(order)
            for column, color in ((0, BLUE), (2, ORANGE)):
                points = paths[future, :, column : column + 2]
                for a, b in zip(points[:-1], points[1:], strict=True):
                    if np.linalg.norm(b - a) < 1e-4:
                        continue
                    geom = self._add(mujoco.mjtGeom.mjGEOM_CAPSULE, (*color, 0.15 + 0.85 * good**4))
                    if geom is not None:
                        ends = np.array([*a, 0.012]), np.array([*b, 0.012])
                        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.008, *ends)


def font_file():
    from matplotlib import font_manager

    return font_manager.findfont("DejaVu Sans")


FROM_THE_SIDE = {"lookat": (-1.0, 0.0, 0.4), "distance": 5.6, "azimuth": 60, "elevation": -28}


def film(scene, planners, direction, seed, limit, size, view, titles=None):
    """Yields one picture after the other."""
    takes = []
    for name, title in zip(planners, titles or planners, strict=True):
        if direction is None:
            sim, task = like_the_paper(scene, np.random.default_rng(seed))
        else:
            sim, task = around(scene, direction, 1.5, np.random.default_rng([seed, direction]))
        planner, plan_every = make_planner(name, task, threads=0, seed=seed, keep_paths=True)
        camera = Camera(scene, task.goal, size, view, title)
        takes.append((camera, work(sim, task, planner, plan_every, limit)))
    last = [None] * len(takes)
    for frames in zip_longest(*(frames for _, frames in takes)):
        for i, frame in enumerate(frames):  # who is finished waits for the others
            if frame is not None:
                last[i] = takes[i][0].shoot(frame)
        yield np.hstack(last)


def save(pictures, out, every=1):
    import imageio.v2 as imageio

    if Path(out).suffix == ".gif":
        frames = [Image.fromarray(p) for p in list(pictures)[::every]]
        colors = frames[len(frames) // 2].quantize(colors=128, dither=Image.Dither.NONE)
        frames = [f.quantize(palette=colors, dither=Image.Dither.NONE) for f in frames]
        frames[0].save(
            out, save_all=True, append_images=frames[1:], loop=0,
            duration=round(1000 * every / FRAMES_PER_SECOND),
        )  # fmt: skip
    else:
        with imageio.get_writer(
            out, fps=FRAMES_PER_SECOND, quality=8, macro_block_size=8
        ) as writer:
            for picture in pictures:
                writer.append_data(picture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", choices=["box", "chair", "table", "door"])
    parser.add_argument(
        "planner", nargs="*", default=["network"], help=f"any of: {', '.join(PLANNERS)}"
    )
    parser.add_argument(
        "--direction", type=int, help="of the goal, in degrees. Default: like the paper"
    )
    parser.add_argument("--titles", nargs="+", help="what to write above each planner")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=float, default=30, help="seconds")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540))
    parser.add_argument("--every", type=int, default=1, help="for a gif: keep every n-th picture")
    parser.add_argument("--out", type=Path, default=Path("film.mp4"))
    o = parser.parse_args()
    pictures = film(
        o.scene, o.planner, o.direction, o.seed, o.limit, o.size, FROM_THE_SIDE, o.titles
    )
    save(pictures, o.out, o.every)
