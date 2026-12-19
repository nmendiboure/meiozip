"""Surface of the nucleus, to show it in OVITO. Made by Blender."""

import subprocess

# Run by the Python of Blender: bpy cannot be installed in ours (3.14)
BLENDER_SCRIPT = """
import sys
import bpy

radius, path = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
bpy.ops.mesh.primitive_uv_sphere_add(
    segments=128, ring_count=64, radius=float(radius), location=(0, 0, 0),
)
bpy.ops.wm.obj_export(filepath=path, export_materials=False)
"""


def make_sphere(radius, path):
    """Write a sphere around (0, 0, 0) to an .obj file.

    radius in the unit of the GSD files: beads (see files.export_gsd).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "blender", "--background", "--factory-startup",
        "--python-exit-code", "1", "--python-expr", BLENDER_SCRIPT,
        "--", str(radius), str(path.resolve()),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(
            "Blender not found: install it, `blender` must be in the PATH"
        ) from None
    if result.returncode != 0:
        raise RuntimeError(f"Blender failed:\n{result.stdout}{result.stderr}")
