"""
3D Tennis Racket Model Generator.
Creates a procedural tennis racket mesh for pyqtgraph.opengl rendering.
"""

import numpy as np
import pyqtgraph.opengl as gl


def create_racket_mesh() -> list[gl.GLMeshItem]:
    """
    Create a simplified 3D tennis racket model from geometric primitives.
    Returns a list of GLMeshItem objects to add to the 3D view.

    The model is positioned so that the pivot point (rotation axis) is at
    the origin. The pivot is at 1/5 of the racket head center line
    (parallel to the handle), measured from the handle side.

    Coordinate convention:
        X-axis: along the handle (parallel to racket face)
        Y-axis: racket width (parallel to racket face, perpendicular to handle)
        Z-axis: perpendicular to racket face
    """
    items = []

    # --- Geometry parameters ---
    handle_length = 4.0
    throat_length = 1.0
    head_handle_extent = 2.8   # X half-extent (along handle direction)

    # Compute pivot X: 1/5 of racket head center line from the handle side
    head_center_x_abs = handle_length / 2 + throat_length + 2.5  # = 5.5
    head_bottom_x = head_center_x_abs - head_handle_extent       # = 2.7
    head_top_x = head_center_x_abs + head_handle_extent          # = 8.3
    pivot_x = head_bottom_x + (head_top_x - head_bottom_x) / 5  # = 3.82

    # --- Handle (cylinder along X-axis) ---
    handle_radius = 0.15
    handle_segments = 16
    handle_mesh = _create_cylinder(
        radius=handle_radius,
        height=handle_length,
        segments=handle_segments,
        offset_x=-handle_length / 2 - pivot_x
    )
    handle_item = gl.GLMeshItem(
        meshdata=handle_mesh,
        smooth=True,
        color=(0.55, 0.35, 0.15, 1.0),  # Brown wood color
        shader='shaded',
        glOptions='opaque'
    )
    items.append(handle_item)

    # --- Throat/Shaft (slightly wider transition) ---
    throat_mesh = _create_cylinder(
        radius=0.2,
        height=throat_length,
        segments=16,
        offset_x=handle_length / 2 - pivot_x
    )
    throat_item = gl.GLMeshItem(
        meshdata=throat_mesh,
        smooth=True,
        color=(0.6, 0.6, 0.6, 1.0),  # Grey
        shader='shaded',
        glOptions='opaque'
    )
    items.append(throat_item)

    # --- Racket Head (elliptical ring) ---
    head_center_x = head_center_x_abs - pivot_x
    head_width = 2.2    # Y half-extent (racket width)
    head_depth = 0.15   # Z thickness

    head_mesh = _create_elliptical_ring(
        x_radius=head_handle_extent,
        y_radius=head_width,
        thickness=0.2,
        depth=head_depth,
        segments=48,
        center_x=head_center_x
    )
    head_item = gl.GLMeshItem(
        meshdata=head_mesh,
        smooth=True,
        color=(0.2, 0.6, 0.9, 1.0),  # Blue frame
        shader='shaded',
        glOptions='opaque'
    )
    items.append(head_item)

    # --- String bed (flat semi-transparent quad) ---
    string_mesh = _create_string_bed(
        x_radius=head_handle_extent - 0.2,
        y_radius=head_width - 0.2,
        center_x=head_center_x,
        segments=24
    )
    string_item = gl.GLMeshItem(
        meshdata=string_mesh,
        smooth=False,
        color=(0.9, 0.9, 0.9, 0.3),  # Semi-transparent white
        shader='shaded',
        glOptions='translucent'
    )
    items.append(string_item)

    # --- Coordinate axes indicator (for debugging, small) ---
    # Not added by default, caller can add if needed

    return items


def _create_cylinder(radius: float, height: float, segments: int,
                     offset_x: float = 0) -> gl.MeshData:
    """Create a cylinder mesh along X-axis."""
    angles = np.linspace(0, 2 * np.pi, segments + 1)[:-1]

    # Vertices: top ring + bottom ring + 2 center points
    n = segments
    verts = np.zeros((2 * n + 2, 3), dtype=np.float32)

    # Bottom ring (at offset_x)
    for i, a in enumerate(angles):
        verts[i] = [offset_x, radius * np.cos(a), radius * np.sin(a)]

    # Top ring (at offset_x + height)
    for i, a in enumerate(angles):
        verts[n + i] = [offset_x + height, radius * np.cos(a), radius * np.sin(a)]

    # Center points for caps
    verts[2 * n] = [offset_x, 0, 0]
    verts[2 * n + 1] = [offset_x + height, 0, 0]

    # Faces
    faces = []
    for i in range(n):
        i_next = (i + 1) % n
        # Side faces (2 triangles per quad)
        faces.append([i, i_next, n + i_next])
        faces.append([i, n + i_next, n + i])
        # Bottom cap
        faces.append([2 * n, i_next, i])
        # Top cap
        faces.append([2 * n + 1, n + i, n + i_next])

    faces = np.array(faces, dtype=np.uint32)
    md = gl.MeshData(vertexes=verts, faces=faces)
    return md


def _create_elliptical_ring(x_radius: float, y_radius: float,
                             thickness: float, depth: float,
                             segments: int, center_x: float) -> gl.MeshData:
    """Create an elliptical ring (racket head frame) in the XY plane."""
    angles = np.linspace(0, 2 * np.pi, segments + 1)[:-1]
    n = segments

    # Outer and inner ellipse points
    outer_x = x_radius * np.cos(angles) + center_x
    outer_y = y_radius * np.sin(angles)
    inner_x = (x_radius - thickness) * np.cos(angles) + center_x
    inner_y = (y_radius - thickness) * np.sin(angles)

    # 4 rings: outer-front, outer-back, inner-front, inner-back
    verts = np.zeros((4 * n, 3), dtype=np.float32)
    for i in range(n):
        verts[i] = [outer_x[i], outer_y[i], depth / 2]           # outer front
        verts[n + i] = [outer_x[i], outer_y[i], -depth / 2]      # outer back
        verts[2 * n + i] = [inner_x[i], inner_y[i], depth / 2]   # inner front
        verts[3 * n + i] = [inner_x[i], inner_y[i], -depth / 2]  # inner back

    faces = []
    for i in range(n):
        i_next = (i + 1) % n
        # Outer surface
        faces.append([i, i_next, n + i_next])
        faces.append([i, n + i_next, n + i])
        # Inner surface
        faces.append([2 * n + i, 3 * n + i_next, 2 * n + i_next])
        faces.append([2 * n + i, 3 * n + i, 3 * n + i_next])
        # Front face (outer to inner)
        faces.append([i, 2 * n + i_next, i_next])
        faces.append([i, 2 * n + i, 2 * n + i_next])
        # Back face
        faces.append([n + i, n + i_next, 3 * n + i_next])
        faces.append([n + i, 3 * n + i_next, 3 * n + i])

    faces = np.array(faces, dtype=np.uint32)
    return gl.MeshData(vertexes=verts, faces=faces)


def _create_string_bed(x_radius: float, y_radius: float,
                       center_x: float, segments: int) -> gl.MeshData:
    """Create a flat elliptical disc representing the string bed."""
    angles = np.linspace(0, 2 * np.pi, segments + 1)[:-1]
    n = segments

    verts = np.zeros((n + 1, 3), dtype=np.float32)
    # Center vertex
    verts[0] = [center_x, 0, 0]
    # Edge vertices
    for i, a in enumerate(angles):
        verts[i + 1] = [x_radius * np.cos(a) + center_x, y_radius * np.sin(a), 0]

    faces = []
    for i in range(n):
        i_next = (i % n) + 1
        i_curr = i + 1
        faces.append([0, i_curr, i_next])

    faces = np.array(faces, dtype=np.uint32)
    return gl.MeshData(vertexes=verts, faces=faces)
