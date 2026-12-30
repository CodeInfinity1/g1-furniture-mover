The robot, the objects and the walking policy come from other projects:

| What | From | License |
|---|---|---|
| `g1.xml`, `meshes/` | the Unitree G1 model as it is in [mjlab](https://github.com/mujocolab/mjlab), taken from [Sumo](https://github.com/rai-opensource/sumo) (commit 4cea4e4) | `licenses/unitree.txt`, `licenses/mjlab.txt` |
| `box.xml`, `table.xml`, `door.xml`, `chair.xml` | the sizes, masses and friction of Sumo's four G1 scenes, written down again | `licenses/sumo.txt` |
| `chair_shapes.xml`, `meshes/chair.stl` | Sumo's yellow chair, with fewer triangles | `licenses/sumo.txt` |

`tools/import_sumo.py` made `g1.xml`, `meshes/` and `chair_shapes.xml`. With the box, the table and the
door, the physics is exactly the same as in Sumo. The chair's collision shape is up to 3 mm smaller.
