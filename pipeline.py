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



from function import (
    simplify_mesh,
    detect_patches,
    parameterize_patch_planar,
    pack_uvs,
    enforce_disk_topology,
    detect_seams,
    merge_close_vertices,
    merge_close_vertices_open3d,
    parse_args,
    _export_fbx_with_sdk
)

# ────────────────────────────────────────────────────────────────────────────────



def main():


    # import argparser and other data...
    args = parse_args()
  
    step_path = args.input
    tex_path = args.texture
    

    if not os.path.isfile(step_path):
        print(f"[!] Cannot find input STEP file: {step_path}")
        sys.exit(1)

    # 1. Load + Tessellate STEP → raw mesh
    # print(f"[*] Loading & tessellating `{step_path}` ...")
    # import_geometry_with_occ(step_path, out)
    # raw_mesh = load_step_as_trimesh(step_path, linear_deflection=0.02)
  
    reader = STEPControl_Reader()
    status = reader.ReadFile(step_path)
    if status != IFSelect_RetDone:
        print(f"[!] Error reading STEP file: {step_path}")
        sys.exit(1)
    reader.TransferRoots()
    shape = reader.OneShape()
 
    # Tessellate the shape into a mesh (triangulation)



    
    deflection = args.deflection
    print(f"[+] Deflection= {deflection}")
    mesh_mesher = BRepMesh_IncrementalMesh(shape, deflection)
    mesh_mesher.Perform()
    vertices = []
    faces = []
    vertex_map = {}
    def get_vid(pnt):
        key = (round(pnt.X(), 6), round(pnt.Y(), 6), round(pnt.Z(), 6))
        if key not in vertex_map:
            vertex_map[key] = len(vertices)
            vertices.append([pnt.X(), pnt.Y(), pnt.Z()])
        return vertex_map[key]
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = topods.Face(explorer.Current())
        loc = face.Location()
        tri = BRep_Tool.Triangulation(face, loc)
        if tri is not None:
            trsf = loc.Transformation()
            n_tri = tri.NbTriangles()
            for i in range(1, n_tri + 1):
                poly_tri = tri.Triangle(i)
                ids = poly_tri.Get()
                pnt0 = tri.Node(ids[0]).Transformed(trsf)
                pnt1 = tri.Node(ids[1]).Transformed(trsf)
                pnt2 = tri.Node(ids[2]).Transformed(trsf)
                v0 = get_vid(pnt0)
                v1 = get_vid(pnt1)
                v2 = get_vid(pnt2)
                faces.append([v0, v1, v2])
        explorer.Next()
    vertices = np.array(vertices, dtype=np.float64)
    faces = np.array(faces, dtype=np.int64)
    raw_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    print(f"[+] STEP → raw mesh: {len(raw_mesh.vertices)} verts, {len(raw_mesh.faces)} faces")




    # 2. Simplify / Decimate (if requested)
    if 0 <= args.simplify <= 1.0:
        sim=args.simplify
        print(sim)
        print(f"[*] Simplifying mesh (ratio={sim}) ...")
        mesh_s = simplify_mesh(raw_mesh, ratio=sim)

    print(f"[+] After simplify: {len(mesh_s.vertices)} verts, {len(mesh_s.faces)} faces")
    print(f"[+] STEP → raw mesh: {len(mesh_s.vertices)} verts, {len(mesh_s.faces)} faces")
    # 3. Detect Patches
    print("[*] Detecting patches ...")
    patches = detect_patches(mesh_s)
    print(f"[+] {len(patches)} patches found")

    # 4. Enforce disk topology on each patch
    adjusted_patches = []
    for idx, p in enumerate(patches):
        fixed = enforce_disk_topology(p)
        adjusted_patches.append(fixed)
    print("[+] Disk‐topology enforced per patch")


    # 5. Parameterize each patch via PCA BEST-FIT PLANE (compute (u,v) for each patch‐vertex)
    patch_uvs = []
    for idx, p in enumerate(adjusted_patches):
     uv = parameterize_patch_planar(p)
     patch_uvs.append(uv)
    print("[+] UV Mapping Done...")
    

    # 6. Pack all UV islands into [0,1]×[0,1] with our simple grid‐packer
    all_uvs = pack_uvs(patch_uvs)
    print("[+] UV Packed sucessfully...")
    # all_uvs now has shape (sum(len(patch_i_vertices)), 2)    

    # 7. Combine all patches back into one mesh
    combined = trimesh.util.concatenate(adjusted_patches)
    print(f"[+] Combined mesh: {len(combined.vertices)} verts, {len(combined.faces)} faces")




    # 8. Detect seams (dihedral angle > threshold) not used utill now -_-
    angle_rad = np.deg2rad(args.angle_threshold)
    seams = detect_seams(combined, angle_threshold_rad=angle_rad)
    print(f"[+] Detected {len(seams)} seam‐edges (angle > {args.angle_threshold}°)")

    # 9. Weld (merge) vertices if tolerance > 0
    if args.merge_tolerance > 0:
        print(f"[*] Merging vertices within tol={args.merge_tolerance} ...")
        #combined = merge_close_vertices(combined, tolerance=args.merge_tolerance)
        combined = merge_close_vertices_open3d(combined, tolerance=args.merge_tolerance)
        print(f"[+] After merge: {len(combined.vertices)} verts, {len(combined.faces)} faces")
        original_vertex_count = len(combined.vertices)
        print(f"Before merge: {original_vertex_count} vertices")
        print(f"After merge: {len(combined.vertices)} vertices")
    # 10. Cleanup + recompute normals
    #  Cleanup (normals are computed lazily by Trimesh on export/access)
    print("[+] Cleaning Up  normals and duplicate faces...")
    combined.rezero()                    
    combined.remove_duplicate_faces()
    combined.remove_unreferenced_vertices()
    _ = combined.vertex_normals  # force normal computation if needed

    # 11. Export to each requested format
    print("[+] Initialize Exporting to 3d formats...")
    base = os.path.splitext(os.path.basename(step_path))[0]

    out_dir = os.getcwd()
    temp=combined.copy()

    for fmt in args.formats:
        out_file = os.path.join(out_dir, f"./result/{base}_processed.{fmt}")
        if fmt in ['stl', 'ply']:
            combined.export(out_file)
            print(f"[+] Exported {fmt.upper()} (no UV) → {out_file}")
            

        elif fmt in ['obj']:
            # OBJ supports UV directly via TextureVisuals
            if tex_path:
             im = Image.open(tex_path)
             material = trimesh.visual.material.SimpleMaterial(image=im , diffuse=(1.0, 1.0, 1.0))
             visual = trimesh.visual.TextureVisuals(uv=all_uvs,image=im,material=material)
             temp.visual = visual
            else:
             temp.visual = trimesh.visual.TextureVisuals(uv=all_uvs)
             
            temp.export(out_file)
            print(f"[+] Exported OBJ (with UV{', texture' if tex_path else ''}) → {out_file}")

            # v, f  = igl.read_triangle_mesh("model_processed.obj")
            # p = plot(v, f,uv=all_uvs ,shading={"wireframe": True, "flat": False})
            # p.save("harmonic_param.html")
            # print("Written harmonic_param.html — open it to view.")


        elif fmt in ['gltf', 'glb']:
            # if tex_path:
            #  im = Image.open(tex_path)
            mesh = trimesh.load(base+'_processed.obj', process=False)
            #  material = trimesh.visual.material.SimpleMaterial(image=im)
            #  visual = trimesh.visual.TextureVisuals(uv=all_uvs,image=im,material=material)
            #  temp.visual = visual
            # else:
            #  temp.visual = trimesh.visual.TextureVisuals(uv=all_uvs)
             
            export_data = mesh.export(file_type='glb')
            with open(base+'_processed.glb', 'wb') as f:
              f.write(export_data)
            print(f"[+] Exported {fmt.upper()} (with UV{', texture' if tex_path else ''}) → {out_file}")
          


        elif fmt == 'fbx':
            if HAVE_FBX:
               
                _export_fbx_with_sdk(combined, out_file, uvs=all_uvs, texture_path="./material_0.jpeg")
              #  import subprocess as iii

                out_file = "model_processed.fbx"
               # iii.run(["f3d", "model_processed.fbx"])
            else:
                print(f"[!] FBX export requested but FBX SDK not installed. Skipping {out_file}")

        else:
            print(f"[!] Unsupported format '{fmt}' – skipping.")

    print("[*] Done.")

    # 12. Visualize
    Vismesh = o3d.io.read_triangle_mesh("./result/"+base+"_processed.obj")
    Vismesh.compute_vertex_normals()
    print(np.asarray(Vismesh.triangle_normals))
    o3d.visualization.draw_geometries([Vismesh])
    # visualize_with_trimesh(temp)


if __name__ == "__main__":
    main()
