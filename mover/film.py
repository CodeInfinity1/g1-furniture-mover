"""Films a robot at work: python -m mover.film box --direction 135 --out film.mp4

With several objects or planners, they all get filmed side by side. With --goals, the goal moves on
as soon as the object is there. The lines are the futures that the planner has just simulated: where
the robot would go (blue, on the floor), and where the object would go (white, on top of it). The
brighter ones are better.
"""

import argparse
import subprocess
from itertools import zip_longest
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mover import HOME
from mover.evaluate import PLANNERS, make_planner
from mover.starts import around, like_the_paper

TICK = 0.02  # seconds
REST = 1.0  # seconds that the robot stands still when the job is done
BLUE, WHITE, GREEN = (0.10, 0.45, 0.95), (1.0, 1.0, 1.0), (0.15, 0.65, 0.35)
TOP = {"box": 1.0, "chair": 0.5, "table": 0.78, "door": 0}  # of the object, in metres


def work(sim, task, planner, plan_every, limit, step, goals=()):
    """Like mover.run, but yields what there is to see, every `step` seconds."""
    goals = list(goals)
    paths, scores, text, rest_until = None, None, "", None
    tick = 0
    while rest_until is None or sim.time < rest_until or goals:
        if rest_until is not None and sim.time >= rest_until:
            task.goal, rest_until = goals.pop(0), None
        if rest_until is None and tick % round(plan_every / TICK) == 0:
            planner.plan(sim)
            paths, scores = planner.paths, np.array(planner.scores)
            text = f"{sim.time:.0f} s"
        if tick % round(step / TICK) == 0:
            now = {"qpos": sim.qpos, "goal": task.goal, "text": text}
            yield now | {"paths": paths, "scores": scores}
        if rest_until is None and (task.done(sim) or sim.time >= limit):
            rest_until, paths = sim.time + REST, None
            text = f"done after {sim.time:.1f} s" if task.done(sim) else "time is up"
            goals = goals if task.done(sim) else []
        sim.walk(planner.command(sim.time) if rest_until is None else [0, 0, 0], TICK)
        tick += 1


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
    def __init__(self, scene, size, view, title=""):
        self.model = studio(scene)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, size[1], size[0])
        self.view = mujoco.MjvCamera()
        self.view.lookat[:] = view["lookat"]
        self.view.distance, self.view.azimuth, self.view.elevation = (
            view["distance"], view["azimuth"], view["elevation"],
        )  # fmt: skip
        self.title, self.has_object, self.top = title, scene != "door", TOP[scene]
        self.font = ImageFont.truetype(str(font_file()), max(13, size[1] // 22))
        self.margin = size[1] // 28

    def shoot(self, frame):
        self.data.qpos[:] = frame["qpos"]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.view)
        if self.has_object:
            mark_goal(self.renderer.scene, frame["goal"])
        if frame["paths"] is not None:
            draw_futures(self.renderer.scene, frame["paths"], frame["scores"], self.top)
        picture = Image.fromarray(self.renderer.render())
        draw = ImageDraw.Draw(picture)
        draw.text((self.margin, self.margin), self.title, (25, 25, 25), self.font)
        right = picture.width - self.margin - draw.textlength(frame["text"], self.font)
        draw.text((right, self.margin), frame["text"], (25, 25, 25), self.font)
        return np.asarray(picture)


def add_shape(scene, kind, rgba):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.float32(rgba))
    scene.ngeom += 1
    return geom


def mark_goal(scene, goal):
    geom = add_shape(scene, mujoco.mjtGeom.mjGEOM_BOX, (*GREEN, 0.45))
    geom.pos[:], geom.size[:] = (*goal, 0.003), (0.3, 0.3, 0.002)
    geom.emission = 0.4


def draw_futures(scene, paths, scores, top):
    capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
    order = np.argsort(-scores)  # the best one is drawn last, on top
    for rank, future in enumerate(order, start=1):
        for column, color, height in ((0, BLUE, 0.02), (2, WHITE, top + 0.02)):
            points = paths[future, :, column : column + 2]
            for a, b in zip(points[:-1], points[1:], strict=True):
                if np.linalg.norm(b - a) < 1e-4:
                    continue
                geom = add_shape(scene, capsule, (*color, 0.15 + 0.85 * (rank / len(order)) ** 4))
                if geom is not None:
                    mujoco.mjv_connector(geom, capsule, 0.013, [*a, height], [*b, height])


def font_file():
    from matplotlib import font_manager

    return font_manager.findfont("DejaVu Sans")


FROM_THE_SIDE = {"lookat": (-1.0, 0.0, 0.3), "distance": 5.0, "azimuth": 50, "elevation": -38}


def film(takes, direction, seed, limit, size, view, step=0.04, goals=()):
    """takes: scene, planner and title of everything that is filmed side by side.

    Yields one picture after the other, one for every `step` seconds.
    """
    films = []
    for scene, name, title in takes:
        if direction is None:
            sim, task = like_the_paper(scene, np.random.default_rng(seed))
        else:
            sim, task = around(scene, direction, 1.5, np.random.default_rng([seed, direction]))
        planner, plan_every = make_planner(name, task, threads=0, seed=seed, keep_paths=True)
        frames = work(sim, task, planner, plan_every, limit, step, goals)
        films.append((Camera(scene, size, view, title), frames))
    last = [None] * len(films)
    for frames in zip_longest(*(frames for _, frames in films)):
        for i, frame in enumerate(frames):  # who is finished waits for the others
            if frame is not None:
                last[i] = films[i][0].shoot(frame)
        yield np.hstack(last)


def save(pictures, out, per_second):
    """Writes an mp4 or a gif."""
    from imageio_ffmpeg import get_ffmpeg_exe

    if Path(out).suffix == ".gif":
        few_colors = "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
        how = ["-filter_complex", few_colors + "[b][p]paletteuse=dither=none:diff_mode=rectangle"]
    else:
        even = ["-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2"]
        how = [*even, "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
    ffmpeg = None
    for picture in pictures:
        if ffmpeg is None:
            height, width, _ = picture.shape
            raw = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
            command = [get_ffmpeg_exe(), "-y", "-loglevel", "error", *raw, "-r", str(per_second)]
            ffmpeg = subprocess.Popen([*command, "-i", "-", *how, str(out)], stdin=subprocess.PIPE)
        ffmpeg.stdin.write(picture.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError(f"could not write {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scenes", nargs="+", choices=["box", "chair", "table", "door"])
    parser.add_argument("--planners", nargs="+", choices=PLANNERS, default=["network"])
    parser.add_argument(
        "--direction", type=int, help="of the goal, in degrees. Default: like the paper"
    )
    parser.add_argument(
        "--goals", type=float, nargs="+", default=[], help="where to go next: x y, x y, ..."
    )
    parser.add_argument("--titles", nargs="+", help="what to write above each of them")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=float, default=30, help="seconds")
    parser.add_argument("--size", type=int, nargs=2, default=(960, 540))
    parser.add_argument("--speed", type=float, default=1, help="2: twice as fast as it really is")
    parser.add_argument("--per-second", type=float, default=25, help="pictures")
    parser.add_argument(
        "--view",
        type=float,
        nargs=6,
        help="of the camera: looks at x, y, z, distance, azimuth, elevation",
    )
    parser.add_argument("--out", type=Path, default=Path("film.mp4"))
    o = parser.parse_args()
    pairs = [(scene, planner) for scene in o.scenes for planner in o.planners]
    titles = o.titles or [""] * len(pairs)
    takes = [(*pair, title) for pair, title in zip(pairs, titles, strict=True)]
    goals = list(zip(o.goals[::2], o.goals[1::2], strict=True))
    view = FROM_THE_SIDE
    if o.view:
        view = {
            "lookat": o.view[:3],
            "distance": o.view[3],
            "azimuth": o.view[4],
            "elevation": o.view[5],
        }
    step = o.speed / o.per_second
    save(film(takes, o.direction, o.seed, o.limit, o.size, view, step, goals), o.out, o.per_second)
