"""
Generate a bump-refined rectangular mesh with Gmsh and convert to XDMF for FEniCS.

The default geometry is graded_injection.geo (single region, bump refinement on all
boundaries). Parameters are injected into the .geo file using Gmsh -setnumber.

Example:
    python make_gmsh_mesh.py --hx 0.02 --hy 0.01 --bump-x 0.2 --bump-y 0.2
"""
import argparse
import subprocess
import sys

import meshio


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--geo", default="graded_injection.geo", help="Gmsh .geo file")
    p.add_argument("--msh", default="graded_injection.msh", help="Output .msh")
    p.add_argument("--xdmf", default="graded_injection.xdmf", help="Output XDMF for cells")
    p.add_argument("--facet-xdmf", default="graded_injection_facets.xdmf", help="Output XDMF for facets")
    p.add_argument("--gmsh", default="gmsh", help="Path to gmsh executable")
    p.add_argument("--dim", type=int, default=2, help="Mesh dimension")
    p.add_argument("--hx", type=float, default=0.01, help="Target size along x")
    p.add_argument("--hy", type=float, default=0.01, help="Target size along y")
    p.add_argument("--bump-x", type=float, default=0.2, help="Clustering factor at left/right boundaries")
    p.add_argument("--bump-y", type=float, default=0.2, help="Clustering factor at bottom/top boundaries")
    return p.parse_args()


def main():
    args = parse_args()

    required_params = ["hx", "hy", "bump_x", "bump_y"]
    try:
        with open(args.geo, "r") as geo_file:
            geo_text = geo_file.read()
        missing = [name for name in required_params if name not in geo_text]
        if missing:
            sys.stderr.write(
                "Warning: {0} does not define {1}.\n".format(
                    args.geo, ", ".join(missing)
                )
            )
    except OSError as exc:
        sys.stderr.write("Warning: could not read {0}: {1}\n".format(args.geo, exc))

    gmsh_cmd = [
        args.gmsh,
        "-{0}".format(args.dim),
        args.geo,
        "-o",
        args.msh,
        "-setnumber", "hx", str(args.hx),
        "-setnumber", "hy", str(args.hy),
        "-setnumber", "bump_x", str(args.bump_x),
        "-setnumber", "bump_y", str(args.bump_y),
    ]
    try:
        subprocess.check_call(gmsh_cmd)
    except subprocess.CalledProcessError as exc:
        sys.stderr.write("Gmsh failed: {0}\n".format(exc))
        return 1

    m = meshio.read(args.msh)

    # Strip z-coordinate for 2D meshes (gmsh always writes 3D points)
    points = m.points[:, :args.dim] if m.points.shape[1] > args.dim else m.points

    tri = m.get_cells_type("triangle")
    line = m.get_cells_type("line")
    tri_data = m.get_cell_data("gmsh:physical", "triangle")
    line_data = m.get_cell_data("gmsh:physical", "line")

    meshio.write(
        args.xdmf,
        meshio.Mesh(points=points, cells=[("triangle", tri)],
                    cell_data={"gmsh:physical": [tri_data]})
    )

    meshio.write(
        args.facet_xdmf,
        meshio.Mesh(points=points, cells=[("line", line)],
                    cell_data={"gmsh:physical": [line_data]})
    )

    sys.stdout.write("Wrote: {0}\n".format(args.xdmf))
    sys.stdout.write("Wrote: {0}\n".format(args.facet_xdmf))
    return 0


if __name__ == "__main__":
    sys.exit(main())
