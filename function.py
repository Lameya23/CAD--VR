#!/usr/bin/env python3
import os
import sys
import argparse
import numpy as np
import trimesh
import open3d as o3d
import subprocess
import subprocess
from PIL import Image




# ───  FBX SDK Python bindings (pure-Python FBX export) ──────────────
try:
    import fbx
    from fbx import FbxManager, FbxScene, FbxIOSettings, FbxExporter, FbxNode, FbxMesh as FbxMeshNode
    HAVE_FBX = True
except ImportError:
    HAVE_FBX = False

# ─── pythonOCC imports for STEP → triangulation ───────────────────────────────
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect    import IFSelect_RetDone
from OCC.Core.BRepMesh    import BRepMesh_IncrementalMesh
from OCC.Core.TopExp      import TopExp_Explorer
from OCC.Core.TopAbs      import TopAbs_FACE
from OCC.Core.TopoDS      import TopoDS_Shape, topods
from OCC.Core.BRep        import BRep_Tool
from OCC.Core.Poly        import Poly_Triangulation

from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Cylinder

import json
import scipy  
import imageio
# ────────────────────────────────────────────────────────────────────────────────


def load_step_as_trimesh(step_path: str, linear_deflection: float = 0.5):
    """
    Load a STEP file using pythonOCC, tessellate it, and extract vertices/faces.
    Returns a Trimesh (with process=False).

    Parameters
    ----------
    step_path : str
        Path to the input .step/.stp file.
    linear_deflection : float
        Tessellation fineness; smaller → denser mesh.

    Returns
    -------
    mesh : trimesh.Trimesh
        A raw mesh of the STEP geometry (vertices, faces).
    """
    reader = STEPControl_Reader()
    status = reader.ReadFile(step_path)
    if status != IFSelect_RetDone:
        raise RuntimeError(f"Failed to read STEP file: {step_path}")

    reader.TransferRoots()
    shape = reader.OneShape()  # TopoDS_Shape

    # Perform tessellation on the entire shape
    BRepMesh_IncrementalMesh(shape, linear_deflection)

    vertices = []
    faces = []
    vertex_map = {}  # maps (x, y, z) → index in vertices list

    def get_vid(pnt):
        """
        Given a gp_Pnt, round its coordinates and return a unique vertex index.
        If the point is new, append to vertices.
        """
        key = (round(pnt.X(), 6), round(pnt.Y(), 6), round(pnt.Z(), 6))
        if key not in vertex_map:
            vertex_map[key] = len(vertices)
            vertices.append([pnt.X(), pnt.Y(), pnt.Z()])
        return vertex_map[key]

    # Iterate over all faces in the shape
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = topods.Face(explorer.Current())  # cast to TopoDS_Face
        loc = face.Location()

        tri = BRep_Tool.Triangulation(face, loc)
        if tri is not None:
            # Use NbTriangles / Triangle(i) and Node(i)
            n_tri = tri.NbTriangles()
            for i in range(1, n_tri + 1):
                poly_tri = tri.Triangle(i)      # Poly_Triangle
                idxs = poly_tri.Get()           # (i1, i2, i3) 1-based
                # Retrieve the 3 points
                p0 = tri.Node(idxs[0])
                p1 = tri.Node(idxs[1])
                p2 = tri.Node(idxs[2])

                vid0 = get_vid(p0)
                vid1 = get_vid(p1)
                vid2 = get_vid(p2)
                faces.append([vid0, vid1, vid2])

        explorer.Next()

    vertices = np.array(vertices, dtype=np.float64)
    faces = np.array(faces, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return mesh

# def import_geometry_with_occ(step_file, output_file):
#     """Imports STEP file and converts to STL using a subprocess."""
#     try:
#         subprocess.run(["python", "step_importer.py", step_file, output_file], check=True)
#         print(f"STEP import completed: {output_file}")
#     except subprocess.CalledProcessError:
#         print("STEP import failed.")
#         exit(1)




def simplify_mesh(mesh: trimesh.Trimesh, ratio) -> trimesh.Trimesh:
    if not (0 < ratio < 1):
        return mesh.simplify_quadric_decimation(0) 
    simplified = mesh.simplify_quadric_decimation(ratio)
    print("#faces: ", len(simplified.faces))
    return simplified


def detect_patches(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """
    Split 'mesh' into connected‐triangle patches

    Returns a list of Trimesh objects, each representing one connected component.
    """
    # 1. Build an Open3D triangle mesh from the current Trimesh
    mesh_o3d = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(mesh.vertices),
        o3d.utility.Vector3iVector(mesh.faces)
    )
    mesh_o3d.compute_vertex_normals()

    # 2. cluster_connected_triangles() now returns (labels, cluster_n_triangles, cluster_area).
    cluster_info = mesh_o3d.cluster_connected_triangles()
    triangle_clusters = np.asarray(cluster_info[0])  # shape = (num_faces,)

    patches = []
    for cluster_id in np.unique(triangle_clusters):
        # 3. face_indices = the global face‐indices in this cluster
        face_indices = np.where(triangle_clusters == cluster_id)[0]
        # e.g. face_indices = array of indices into mesh.faces

        # 4. Gather the global vertex‐indices used by these faces
        global_faces = mesh.faces[face_indices]  # shape = (n_patch_faces, 3)
        unique_vids = np.unique(global_faces.flatten())
        # unique_vids = e.g. array([ 10, 12, 25, 37, ... ])

        # 5. Build a local vertex array for this patch
        patch_verts = mesh.vertices[unique_vids]
        # shape = (n_patch_vertices, 3)

        # 6. Build a mapping: old global‐index → new local‐index
        #    e.g. old_to_new[10] = 0, old_to_new[12] = 1, etc
        old_to_new = {old: new for new, old in enumerate(unique_vids)}

        # 7. Reindex each face
        #    For each face [g0, g1, g2], map → [old_to_new[g0], old_to_new[g1], old_to_new[g2]]
        patch_faces = []
        for gf in global_faces:
            new_face = [old_to_new[int(gf[0])],
                        old_to_new[int(gf[1])],
                        old_to_new[int(gf[2])]]
            patch_faces.append(new_face)
        patch_faces = np.array(patch_faces, dtype=np.int64)

        # 8. Create a new Trimesh for this patch; `process=False` keeps vertex‐order intact
        patch = trimesh.Trimesh(
            vertices=patch_verts.copy(),
            faces=patch_faces.copy(),
            process=False
        )
        # Make sure all face‐normals point consistently “outward”
        patch.fix_normals()
        # patch.remove_duplicate_faces()      # optional cleanup
        # patch.remove_degenerate_faces()     # optional cleanup
        # patch.remove_unreferenced_vertices()# optional cleanup

        patches.append(patch)

    return patches



def parameterize_patch_planar(patch: trimesh.Trimesh) -> np.ndarray:
    """
    Compute a best‐fit plane via PCA on patch.vertices, then project onto that plane
    to get (u,v) for each vertex. Immediately normalize each patch's UVs into [0,1]×[0,1]
    and flip the V coordinate so that V=0 is at the bottom.

    Returns
    -------
    uv : np.ndarray of shape (n_verts, 2)
        The per‐vertex UV coordinates, already normalized and flipped.
    """
    # 1) Get the patch’s vertices (n, 3)
    V = np.asarray(patch.vertices, dtype=np.float64)
    if V.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    # 2) Compute centroid and center the vertices
    centroid = V.mean(axis=0)
    centered = V - centroid  # shape = (n,3)

    # 3) PCA on centered vertices to find best‐fit plane
    #    We compute eigenvectors of the 3×3 covariance matrix
    cov = (centered.T @ centered) / len(centered)  # (3×3)
    eigvals, eigvecs = np.linalg.eigh(cov)
    #    The plane’s normal is the eigenvector with smallest eigenvalue
    #    The other two eigenvectors span the best‐fit plane
    u_dir = eigvecs[:, 2]  # largest eigenvalue → first in‐plane axis
    v_dir = eigvecs[:, 1]  # second eigenvalue → second in‐plane axis

    # 4) Project each vertex onto (u_dir, v_dir)
    uv_u = centered @ u_dir  # shape = (n,)
    uv_v = centered @ v_dir  # shape = (n,)
    uv_raw = np.vstack([uv_u, uv_v]).T  # shape = (n,2)

    # 5) Normalize into [0,1] × [0,1] per patch
    #    Translate so that (min_u, min_v) → (0,0)
    u_min, v_min = uv_raw.min(axis=0)
    uv2 = uv_raw.copy()
    uv2[:, 0] -= u_min
    uv2[:, 1] -= v_min

    #    Scale so that (max_u, max_v) → (1,1)
    u_max, v_max = uv2.max(axis=0)
    if u_max > 0:
        uv2[:, 0] /= u_max
    if v_max > 0:
        uv2[:, 1] /= v_max

    # 6) Flip V so that V=0 is at bottom 
    uv2[:, 1] = 1.0 - uv2[:, 1]

    return uv2




def pack_uvs(patch_uvs_list: list[np.ndarray]) -> np.ndarray:
    """
    Given a list of UV arrays (one per patch), each of shape (ni, 2),
    pack them into [0,1]×[0,1] with a simple grid, exactly as before.

    Returns a concatenated UV array of shape (sum(ni), 2),
    corresponding to the vertex ordering in `trimesh.util.concatenate(patches)`.
    """
    N = len(patch_uvs_list)
    if N == 0:
        return np.zeros((0, 2), dtype=np.float64)

    grid_size = int(np.ceil(np.sqrt(N)))
    cell_w = 1.0 / grid_size
    cell_h = 1.0 / grid_size

    packed_uvs = []
    for i, uv in enumerate(patch_uvs_list):
        # 1) bounding‐box in UV
        u_min, v_min = uv.min(axis=0)
        u_max, v_max = uv.max(axis=0)
        w = u_max - u_min
        h = v_max - v_min

        # avoid division by zero
        w = max(w, 1e-8)
        h = max(h, 1e-8)

        # 2) normalize into [0, cell_w] × [0, cell_h]
        local_u = (uv[:, 0] - u_min) / w * cell_w
        local_v = (uv[:, 1] - v_min) / h * cell_h

        # 3) place into grid‐cell
        row = i // grid_size
        col = i % grid_size
        offset_u = col * cell_w
        # flip V‐axis so that row=0 is top
        offset_v = (grid_size - 1 - row) * cell_h

        placed_u = offset_u + local_u
        placed_v = offset_v + local_v

        patch_packed = np.vstack([placed_u, placed_v]).T
        packed_uvs.append(patch_packed)

    all_uvs = np.vstack(packed_uvs).astype(np.float64)
    return all_uvs


def enforce_disk_topology(patch: trimesh.Trimesh) -> trimesh.Trimesh:
    """
    For a given patch (a Trimesh), attempt hole‐filling vs. leaving it cut:
      1. If patch is already watertight, return a copy.
      2. Otherwise:
         a. Create a copy of patch, call fill_holes() on the copy (in‐place).
         b. If that filled copy is not watertight, discard it and return the original patch copy.
         c. If it is watertight, compare mean face‐area of filled copy vs. original patch:
            - Return whichever has smaller mean face area (to minimize distortion).

    Returns a Trimesh (either the filled version or the original), never a bool.
    """
    # 1. If already watertight, just return a clone
    if patch.is_watertight:
        return patch.copy()

    # 2a. Make a copy and fill holes in place
    filled_patch = patch.copy()
    filled_patch.fill_holes()  # modifies filled_patch in situ

    # 2b. If filling still didn't close all holes, return original patch
    if not filled_patch.is_watertight:
        return patch.copy()

    # 2c. Compare mean face areas (a simple proxy for distortion)
    #     If both have faces, compute mean; otherwise default to infinity
    dist_filled = np.mean(filled_patch.area_faces) if len(filled_patch.area_faces) else np.inf
    dist_orig   = np.mean(patch.area_faces)        if len(patch.area_faces)        else np.inf

    # Return whichever is “less distorted” (smaller mean face area)
    if dist_filled < dist_orig:
        return filled_patch
    else:
        return patch.copy()



def detect_seams(mesh: trimesh.Trimesh, angle_threshold_rad: float) -> np.ndarray:
    """
    Detect “seam edges” in the mesh: edges whose dihedral angle > threshold.

    Returns an array of shape (M,2) giving vertex‐index pairs for each seam edge.
    """
    adjacency = mesh.face_adjacency
    angles = mesh.face_adjacency_angles

    seam_edges = []
    for idx, angle in enumerate(angles):
        if angle > angle_threshold_rad:
            f1, f2 = adjacency[idx]
            shared = set(mesh.faces[f1]) & set(mesh.faces[f2])
            if len(shared) == 2:
                v0, v1 = list(shared)
                seam_edges.append([v0, v1])

    return np.array(seam_edges, dtype=np.int64)


def merge_close_vertices(mesh: trimesh.Trimesh, tolerance: float) -> trimesh.Trimesh:
    """
    Weld (merge) exactly duplicate vertices. 
    """
    if tolerance <= 0:
        return mesh
    merged = mesh.copy()
    merged.merge_vertices()  # no keyword argument
    return merged

def merge_close_vertices(mesh: trimesh.Trimesh, tolerance: float) -> trimesh.Trimesh:
    """
    Weld (merge) vertices that are within the given tolerance.
    """
    if tolerance <= 0:
        return mesh.copy()
    # Use Trimesh built-in merge_close for simplicity
    merged = mesh.copy()
    merged.merge_vertices(tolerance=tolerance)
    return merged

def trimesh_to_open3d(tri_mesh):
    vertices = o3d.utility.Vector3dVector(tri_mesh.vertices)
    faces = o3d.utility.Vector3iVector(tri_mesh.faces)
    mesh_o3d = o3d.geometry.TriangleMesh(vertices, faces)
    return mesh_o3d

def merge_close_vertices_open3d(tri_mesh, tolerance):
    #  Trimesh → Open3D
    mesh_o3d = trimesh_to_open3d(tri_mesh)
    # دمج الرؤوس القريبة
    mesh_o3d.merge_close_vertices(tolerance)
    # حساب المعطيات الهندسية من جديد
    mesh_o3d.remove_duplicated_triangles()
    mesh_o3d.remove_degenerate_triangles()
    mesh_o3d.remove_unreferenced_vertices()
    mesh_o3d.remove_duplicated_vertices()
    mesh_o3d.compute_vertex_normals()

    #  Open3D → Trimesh
    vertices = np.asarray(mesh_o3d.vertices)
    faces = np.asarray(mesh_o3d.triangles)

    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

# NOT USED FOR optimization issues but i included it anyway , rather i used a differnt approch in the loop for the conversion process.
def export_mesh(mesh: trimesh.Trimesh, out_path: str):
    """
    Export mesh to out_path based on extension:
      - .stl, .ply, .obj, .glb, .gltf → Trimesh.export
      - .fbx → use Autodesk FBX SDK Python bindings if available.

    Parameters
    ----------
    mesh : trimesh.Trimesh
    out_path : str
    """
    ext = os.path.splitext(out_path)[1].lower()
    if ext in ['.stl', '.ply', '.obj', '.glb', '.gltf']:
        mesh.export(out_path)
        print(f"[+] Exported → {out_path}")
    elif ext == '.fbx':
        if not HAVE_FBX:
            print(f"[!] FBX export requested but Autodesk FBX SDK Python not installed. Skipping {out_path}")
        else:
            _export_fbx_with_sdk(mesh, out_path)
    else:
        print(f"[!] Unsupported extension: {ext}. Supported: .stl, .ply, .obj, .glb, .gltf, .fbx")

#  NEEDS the FBX SDK to be installed
# def _export_fbx_with_sdk(mesh: trimesh.Trimesh, out_path: str, uvs: np.ndarray = None):
#     """
#     Export mesh to FBX using Autodesk FBX SDK Python bindings, including UVs
#     if provided. Requires `import fbx` and proper FBX SDK installation.

#     Parameters
#     ----------
#     mesh : trimesh.Trimesh
#       The combined mesh whose vertices and faces we want to export.
#     out_path : str
#       Path to write .fbx file.
#     uvs : np.ndarray or None
#       If not None, an array of shape (V,2) giving (u,v) per vertex in mesh.vertices.
#       Values should be in [0,1]. Must match mesh.vertices length exactly.
#     """
#     # Initialize FBX Manager & Scene
#     manager = FbxManager.Create()
#     ios = FbxIOSettings.Create(manager, FbxIOSettings.IOSROOT)
#     manager.SetIOSettings(ios)
#     scene = FbxScene.Create(manager, "Scene")

#     # Create a node + mesh attribute
#     node = FbxNode.Create(scene, "MeshNode")
#     fbx_mesh = fbx.FbxMesh.Create(scene, "MeshGeometry")
#     node.SetNodeAttribute(fbx_mesh)
#     scene.GetRootNode().AddChild(node)

#     # 1) Create control points (vertices)
#     verts = np.asarray(mesh.vertices, dtype=np.float64)
#     num_verts = len(verts)
#     fbx_mesh.InitControlPoints(num_verts)
#     for i, v in enumerate(verts):
#         fbx_mesh.SetControlPointAt(fbx.FbxVector4(v[0], v[1], v[2]), i)

#     # 2) Create polygons (triangles)
#     faces = np.asarray(mesh.faces, dtype=np.int64)
#     num_faces = len(faces)
#     fbx_mesh.SetPolygonCount(num_faces)
#     for i, face in enumerate(faces):
#         # Each face is a triple of vertex indices
#         fbx_mesh.BeginPolygon()
#         fbx_mesh.AddPolygon(int(face[0]))
#         fbx_mesh.AddPolygon(int(face[1]))
#         fbx_mesh.AddPolygon(int(face[2]))
#         fbx_mesh.EndPolygon()

#     # 3) If UVs are given, create a UV layer
#     if uvs is not None:
#         # Make sure uvs has same length as mesh.vertices
#         if len(uvs) != num_verts:
#             print(f"[!] UV array length ({len(uvs)}) != vertex count ({num_verts}). Skipping UVs.")
#         else:
#             # Create one UV layer named “UVMap”
#             uv_element = fbx.FbxLayerElementUV.Create(fbx_mesh, "UVMap")
#             uv_element.SetMappingMode(fbx.FbxLayerElement.eByPolygonVertex)
#             uv_element.SetReferenceMode(fbx.FbxLayerElement.eDirect)
#             # Attach UV layer to layer 0
#             layer = fbx_mesh.GetLayer(0)
#             if layer is None:
#                 mesh_layer = fbx.FbxLayer.Create(scene, "")
#                 fbx_mesh.AddLayer(mesh_layer)
#                 layer = fbx_mesh.GetLayer(0)
#             layer.SetUVs(uv_element, fbx.FbxLayerElement.sTextureChannelNames[0])

#             # Now add one UV entry for each polygon‐vertex (i.e. 3 UVs per face)
          
#             for face in faces:
#                 for vid in face:
#                     u, v = float(uvs[vid][0]), float(uvs[vid][1])
#                     uv_element.GetDirectArray().Add(fbx.FbxVector2(u, v))
          

#     # 4) Export
#     exporter = FbxExporter.Create(manager, "")
#     if not exporter.Initialize(out_path, -1, manager.GetIOSettings()):
#         print(f"[!] FBX Exporter initialization failed: {exporter.GetStatus().GetErrorString()}")
#         manager.Destroy()
#         return
#     exporter.Export(scene)
#     exporter.Destroy()
#     manager.Destroy()
#     print(f"[+] FBX (with UVs) saved → {out_path}")
def _export_fbx_with_sdk(mesh: trimesh.Trimesh, out_path: str, uvs: np.ndarray = None, texture_path: str = None):
    import os
    manager = fbx.FbxManager.Create()
    ios = fbx.FbxIOSettings.Create(manager, fbx.IOSROOT)
    manager.SetIOSettings(ios)
    ios.SetBoolProp(fbx.EXP_FBX_EMBEDDED, True)
    scene = fbx.FbxScene.Create(manager, "Scene")

    node = fbx.FbxNode.Create(scene, "MeshNode")
    fbx_mesh = fbx.FbxMesh.Create(scene, "MeshGeometry")
    node.SetNodeAttribute(fbx_mesh)
    scene.GetRootNode().AddChild(node)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    fbx_mesh.InitControlPoints(len(verts))
    for i, v in enumerate(verts):
        fbx_mesh.SetControlPointAt(fbx.FbxVector4(*v), i)

    for face in faces:
        fbx_mesh.BeginPolygon()
        for idx in face:
            fbx_mesh.AddPolygon(int(idx))
        fbx_mesh.EndPolygon()

    if uvs is not None and len(uvs) == len(verts):
        uv_element = fbx.FbxLayerElementUV.Create(fbx_mesh, "UVMap")
        uv_element.SetMappingMode(fbx.FbxLayerElement.eByPolygonVertex)
        uv_element.SetReferenceMode(fbx.FbxLayerElement.eDirect)

        for face in faces:
            for vid in face:
                u, v = float(uvs[vid][0]), float(uvs[vid][1])
                uv_element.GetDirectArray().Add(fbx.FbxVector2(u, v))

        layer = fbx_mesh.GetLayer(0)
        if layer is None:
            layer = fbx.FbxLayer.Create(scene, "")
            fbx_mesh.AddLayer(layer)
        layer.SetUVs(uv_element, fbx.FbxLayerElement.sTextureChannelNames[0])

    # Add texture if provided
    if texture_path and os.path.isfile(texture_path):
        material = fbx.FbxSurfacePhong.Create(scene, "Material")
        material.Diffuse.Set(fbx.FbxDouble3(1.0, 1.0, 1.0))  # Base white
        node.AddMaterial(material)

        texture = fbx.FbxFileTexture.Create(scene, "DiffuseTexture")
        texture.SetFileName("material_0.jpeg")
        texture.SetRelativeFileName("material_0.jpeg") 
        # Set mapping type if available
        mapping_enum = getattr(fbx.FbxTexture, "eUV", None)
        if mapping_enum is not None:
            texture.SetMappingType(mapping_enum)

        # Set material use if available
        material_enum = getattr(fbx.FbxFileTexture, "eModelMaterial", None)
        if material_enum is not None:
            texture.SetMaterialUse(material_enum)

        texture.SetSwapUV(False)
        texture.SetTranslation(0.0, 0.0)
        texture.SetScale(1.0, 1.0)
        texture.SetRotation(0.0, 0.0)

        material.Diffuse.ConnectSrcObject(texture)

    exporter = fbx.FbxExporter.Create(manager, "")
    if not exporter.Initialize(out_path, -1, manager.GetIOSettings()):
        print(f"[!] FBX Exporter initialization failed: {exporter.GetStatus().GetErrorString()}")
        manager.Destroy()
        return

    exporter.Export(scene)
    exporter.Destroy()
    manager.Destroy()
    print(f"[+] FBX (with UV{', texture' if texture_path else ''}) saved → {out_path}")
 

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert a STEP file to STL/GLB/OBJ/FBX with tessellation, decimation, patching, and seam detection."
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input .step/.stp file."
    )
    parser.add_argument(
        "--simplify", "-s",
        type=float,
        default=1.0,
        help="Quadric decimation ratio (0 < ratio < 1). e.g. 0.4 to keep 40% of faces. Default=1.0 (no decimation)."
    )
    parser.add_argument(
        "--angle-threshold", "-a",
        type=float,
        default=30.0,
        help="Dihedral angle threshold (in degrees) above which edges are “seams.” Default=30°."
    )
    parser.add_argument(
        "--merge-tolerance", "-m",
        type=float,
        default=0.0,
        help="Tolerance for welding (merging) nearby vertices. Default=0.0 (no welding)."
    )
    parser.add_argument(
        "--deflection", "-d",
        type=float,
        default=0.1,
        
    )
    parser.add_argument(
        "--formats", "-f",
        nargs="+",
        choices=["stl", "glb", "obj", "fbx","gltf","ply"],
        default=["stl", "glb", "obj"],
        help="List of formats to export. Use ‘fbx’ only if you have Autodesk FBX SDK Python bindings."
    )

    parser.add_argument(
    "--texture", "-t",
    help="(Optional) Path to a texture image file (PNG/JPG)."
)

    return parser.parse_args()

def visualize_with_trimesh(mesh):
   
        print(" Open3D Viewing...")
    
        mesh_o3d = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(mesh.vertices),
            o3d.utility.Vector3iVector(mesh.faces)
        )
        mesh_o3d.compute_vertex_normals()
        print("Try to render a mesh with normals (exist: " +
        str(mesh_o3d.has_vertex_normals()) + ") and colors (exist: " +
        str(mesh_o3d.has_vertex_colors()) + ")")
        o3d.visualization.draw_geometries([mesh_o3d])


# def detect_revolute_joints(shape):
#     """Detects revolute joints by finding coaxial cylindrical surfaces."""
#     joints = []
#     cylinders = []
#     explorer = TopExp_Explorer(shape, TopAbs_FACE)
#     while explorer.More():
#         face = topods.Face(explorer.Current())
#         surf = BRepAdaptor_Surface(face, True)
#         if surf.GetType() == GeomAbs_Cylinder:
#             cyl = surf.Cylinder()
#             axis = cyl.Axis()
#             origin = axis.Location()
#             direction = axis.Direction()
#             r = cyl.Radius()
#             cylinders.append({
#                 "origin": [origin.X(), origin.Y(), origin.Z()],
#                 "axis": [direction.X(), direction.Y(), direction.Z()],
#                 "radius": r
#             })
#         explorer.Next()
#     # Compare each pair of cylinders for shared axis
#     for i, a in enumerate(cylinders):
#         for j, b in enumerate(cylinders):
#             if i >= j:
#                 continue
#             # Check radius similarity
#             if abs(a["radius"] - b["radius"]) < 0.2:
#                 # Check if axes are parallel (dot≈1)
#                 axis_dot = np.dot(a["axis"], b["axis"])
#                 if abs(axis_dot - 1.0) < 1e-3:
#                     joints.append({
#                         "type": "revolute",
#                         "parts": [f"Part{i}", f"Part{j}"],
#                         "axis": a["axis"],
#                         "point": a["origin"],
#                         "limits": [0, 360]  # default rotation limits (degrees)
#                     })
#     return joints

def detect_revolute_joints(shape):
    """Detects revolute joints by finding coaxial cylindrical surfaces."""
    joints = []
    cylinders = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = topods.Face(explorer.Current())
        surf = BRepAdaptor_Surface(face, True)
        if surf.GetType() == GeomAbs_Cylinder:
            cyl = surf.Cylinder()
            axis = cyl.Axis()
            origin = axis.Location()
            direction = axis.Direction()
            r = cyl.Radius()
            cylinders.append({
                "origin": [origin.X(), origin.Y(), origin.Z()],
                "axis": [direction.X(), direction.Y(), direction.Z()],
                "radius": r
            })
        explorer.Next()
    # Compare each pair of cylinders for shared axis
    for i, a in enumerate(cylinders):
        for j, b in enumerate(cylinders):
            if i >= j:
                continue
            # Check radius similarity
            if abs(a["radius"] - b["radius"]) < 0.2:
                # Check if axes are parallel (dot≈1)
                axis_dot = np.dot(a["axis"], b["axis"])
                if abs(axis_dot - 1.0) < 1e-3:
                    joints.append({
                        "type": "revolute",
                        "parts": [f"Part{i}", f"Part{j}"],
                        "axis": a["axis"],
                        "point": a["origin"],
                        "limits": [0, 360]  # default rotation limits (degrees)
                    })
    return joints
