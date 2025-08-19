# -*- coding: utf-8 -*-
"""
Advanced Kinematic Constraint Inference

This script provides a comprehensive set of algorithms to infer kinematic constraints
from detailed geometric information of an assembly. It builds upon previous versions
by enhancing the detection of existing constraints (Revolute, Prismatic, Fixed, Gear)
and introducing new algorithms for more complex joints (Cylindrical, Planar,
Universal, Ball-and-Socket).

The approach combines direct geometric analysis with a graph-based representation
of the assembly to improve accuracy and robustness.
"""

import json
import numpy as np
from collections import defaultdict
from OCC.Core.gp import gp_Dir, gp_Pnt

# --- Enhanced Tolerance Settings ---
GEOMETRIC_TOLERANCE = 1e-5  # Stricter tolerance for geometric checks
ANGULAR_TOLERANCE = 1e-3  # Stricter tolerance for angular checks (in radians)
DISTANCE_TOLERANCE = 1e-4 # Stricter tolerance for proximity checks
RADIUS_TOLERANCE = 1e-5   # Stricter tolerance for radius comparisons

# --- Geometric Helper Functions ---

def normalize_vector(v):
    """Normalizes a numpy vector."""
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm

def are_coaxial(axis1, loc1, axis2, loc2, ang_tol=ANGULAR_TOLERANCE, dist_tol=GEOMETRIC_TOLERANCE):
    """Checks if two axes are coaxial (parallel and collinear)."""
    dir1 = normalize_vector(np.array(axis1))
    dir2 = normalize_vector(np.array(axis2))

    # Check for parallelism
    dot_product = np.dot(dir1, dir2)
    if not np.isclose(abs(dot_product), 1.0, atol=ang_tol):
        return False

    # Check for collinearity
    p1 = np.array(loc1)
    p2 = np.array(loc2)
    vec_p1_p2 = p2 - p1
    cross_product_norm = np.linalg.norm(np.cross(vec_p1_p2, dir1))
    return np.isclose(cross_product_norm, 0.0, atol=dist_tol)

def are_parallel(vec1, vec2, ang_tol=ANGULAR_TOLERANCE):
    """Checks if two vectors are parallel."""
    dir1 = normalize_vector(np.array(vec1))
    dir2 = normalize_vector(np.array(vec2))
    dot_product = np.dot(dir1, dir2)
    return np.isclose(abs(dot_product), 1.0, atol=ang_tol)

def are_perpendicular(vec1, vec2, ang_tol=ANGULAR_TOLERANCE):
    """Checks if two vectors are perpendicular."""
    dir1 = normalize_vector(np.array(vec1))
    dir2 = normalize_vector(np.array(vec2))
    dot_product = np.dot(dir1, dir2)
    return np.isclose(dot_product, 0.0, atol=ang_tol)

def point_line_distance(point, line_point, line_dir):
    """Calculates the distance between a point and a line."""
    p = np.array(point)
    lp = np.array(line_point)
    ld = normalize_vector(np.array(line_dir))
    vec = p - lp
    return np.linalg.norm(np.cross(vec, ld))

def line_line_distance(p1, d1, p2, d2):
    """Calculates the shortest distance between two lines."""
    p1, d1, p2, d2 = np.array(p1), normalize_vector(np.array(d1)), np.array(p2), normalize_vector(np.array(d2))
    n = np.cross(d1, d2)
    n_norm = np.linalg.norm(n)
    if n_norm < ANGULAR_TOLERANCE: # Lines are parallel
        return point_line_distance(p1, p2, d2)
    else:
        return abs(np.dot(p2 - p1, n)) / n_norm

def point_plane_distance(point, plane_loc, plane_normal):
    """Calculates the signed distance from a point to a plane."""
    p = np.array(point)
    pl = np.array(plane_loc)
    pn = normalize_vector(np.array(plane_normal))
    return np.dot(p - pl, pn)

# --- Main Constraint Inference Logic ---

def infer_kinematic_constraints_advanced(detailed_geometry):
    """
    Main function to infer all supported kinematic constraints from detailed geometry.
    """
    constraints = []
    all_faces = []

    for part_name, geometry in detailed_geometry.items():
        for face in geometry.get("faces", []):
            face["part"] = part_name
            all_faces.append(face)

    cylindrical_faces = [f for f in all_faces if f.get("type") == "Cylinder"]
    planar_faces = [f for f in all_faces if f.get("type") == "Plane"]
    spherical_faces = [f for f in all_faces if f.get("type") == "Sphere"]

    # --- Standard Joints ---
    constraints.extend(infer_revolute_joints(cylindrical_faces))
    constraints.extend(infer_prismatic_joints(planar_faces))
    constraints.extend(infer_fixed_joints(all_faces))
    constraints.extend(infer_gear_joints(cylindrical_faces))

    # --- Advanced Joints ---
    constraints.extend(infer_cylindrical_joints(cylindrical_faces))
    constraints.extend(infer_planar_joints(planar_faces))
    constraints.extend(infer_universal_joints(cylindrical_faces))
    constraints.extend(infer_ball_and_socket_joints(spherical_faces))

    # --- Post-processing and Filtering ---
    final_constraints = filter_and_prioritize_constraints(constraints, detailed_geometry)

    return final_constraints

# --- Individual Constraint Inference Functions ---

def infer_revolute_joints(cylindrical_faces):
    """Infers Revolute Joints from coaxial cylindrical faces."""
    constraints = []
    print("\n--- Inferring Revolute Joints ---")
    for i, face1 in enumerate(cylindrical_faces):
        for j, face2 in enumerate(cylindrical_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            if are_coaxial(params1["axis"], params1["location"], params2["axis"], params2["location"]):
                if np.isclose(params1["radius"], params2["radius"], atol=RADIUS_TOLERANCE):
                    print(f"  Detected potential Revolute Joint between {face1['part']} and {face2['part']}")
                    constraints.append({
                        "type": "revolute",
                        "parts": sorted([face1["part"], face2["part"]]),
                        "axis_location": params1["location"],
                        "axis_direction": params1["axis"],
                        "details": {"face1": face1["id"], "face2": face2["id"], "axis_location": params1["location"], "axis_direction": params1["axis"]}
                    })
    print(f"--- Found {len(constraints)} Revolute Joints ---")
    return constraints

def infer_prismatic_joints(planar_faces):
    """Infers Prismatic Joints from parallel, closely-spaced planar faces."""
    constraints = []
    print("\n--- Inferring Prismatic Joints ---")
    
    # Group planar faces by their normal direction (considering parallel and opposite normals)
    normal_groups = defaultdict(list)
    for face in planar_faces:
        normal = normalize_vector(np.array(face["parameters"]["normal"]))
        # Use a quantized normal to group parallel faces, considering both directions
        quantized_normal = tuple(np.round(normal / GEOMETRIC_TOLERANCE).astype(int))
        normal_groups[quantized_normal].append(face)
        normal_groups[tuple(np.round(-normal / GEOMETRIC_TOLERANCE).astype(int))].append(face)

    for normal_key, group_faces in normal_groups.items():
        for i, face1 in enumerate(group_faces):
            for j, face2 in enumerate(group_faces[i+1:]):
                if face1["part"] == face2["part"]: continue

                params1 = face1["parameters"]
                params2 = face2["parameters"]

                # Check if faces are parallel and have opposing normals
                if np.isclose(np.dot(normalize_vector(params1["normal"]),
                                    normalize_vector(params2["normal"])), -1.0, atol=ANGULAR_TOLERANCE):
                    dist = abs(point_plane_distance(params1["location"], params2["location"], params2["normal"]))
                    if np.isclose(dist, 0, atol=DISTANCE_TOLERANCE):
                        # To be a prismatic joint, we need to ensure there are no other constraints
                        # that would restrict movement. This is a simplification.
                        # Further refinement: check for guiding features like parallel edges or cylindrical holes
                        # that would constrain movement to a single axis.
                        print(f"  Detected potential Prismatic Joint between {face1['part']} and {face2['part']}")
                        constraints.append({
                            "type": "prismatic",
                            "parts": sorted([face1["part"], face2["part"]]),
                            "axis_direction": params1["normal"],
                            "details": {"face1": face1["id"], "face2": face2["id"], "distance": dist, "plane_normal": params1["normal"], "plane_location": params1["location"]}
                        })
    print(f"--- Found {len(constraints)} Prismatic Joints ---")
    return constraints

def infer_fixed_joints(all_faces):
    """Infers Fixed Joints from multiple coincident planar faces."""
    constraints = []
    print("\n--- Inferring Fixed Joints ---")
    part_pairs = defaultdict(list)

    planar_faces = [f for f in all_faces if f.get("type") == "Plane"]

    for i, face1 in enumerate(planar_faces):
        for j, face2 in enumerate(planar_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            if are_parallel(params1["normal"], params2["normal"]):
                dist = abs(point_plane_distance(params1["location"], params2["location"], params2["normal"]))
                if np.isclose(dist, 0, atol=DISTANCE_TOLERANCE):
                    pair = tuple(sorted([face1["part"], face2["part"]]))
                    part_pairs[pair].append((face1, face2))

    for pair, coincident_faces in part_pairs.items():
        # A fixed joint is likely if there are multiple, non-parallel coincident faces
        if len(coincident_faces) > 1:
            normals = [normalize_vector(f[0]["parameters"]["normal"]) for f in coincident_faces]
            # Check if normals are not all parallel
            is_non_parallel = False
            for i in range(len(normals)):
                for j in range(i + 1, len(normals)):
                    if not are_parallel(normals[i], normals[j]):
                        is_non_parallel = True
                        break
                if is_non_parallel: break

            if is_non_parallel:
                print(f"  Detected potential Fixed Joint between {list(pair)[0]} and {list(pair)[1]} with {len(coincident_faces)} coincident faces")
                constraints.append({
                    "type": "fixed",
                    "parts": list(pair),
                    "details": {"coincident_face_count": len(coincident_faces), "contact_location": coincident_faces[0][0]["parameters"]["location"], "contact_normal": coincident_faces[0][0]["parameters"]["normal"]}
                })
    print(f"--- Found {len(constraints)} Fixed Joints ---")
    return constraints

def infer_gear_joints(cylindrical_faces):
    """Infers Gear Joints from parallel, non-coaxial cylinders with specific spacing."""
    constraints = []
    print("\n--- Inferring Gear Joints ---")
    for i, face1 in enumerate(cylindrical_faces):
        for j, face2 in enumerate(cylindrical_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            if are_parallel(params1["axis"], params2["axis"]) and not are_coaxial(params1["axis"], params1["location"], params2["axis"], params2["location"]):
                dist = line_line_distance(params1["location"], params1["axis"], params2["location"], params2["axis"])
                sum_radii = params1["radius"] + params2["radius"]

                if np.isclose(dist, sum_radii, atol=DISTANCE_TOLERANCE):
                    print(f"  Detected potential Gear Joint between {face1['part']} and {face2['part']}")
                    constraints.append({
                        "type": "gear",
                        "parts": sorted([face1["part"], face2["part"]]),
                        "axis1": {"location": params1["location"], "direction": params1["axis"]},
                        "axis2": {"location": params2["location"], "direction": params2["axis"]},
                        "gear_ratio": params2["radius"] / params1["radius"],
                        "details": {"face1": face1["id"], "face2": face2["id"], "radius1": params1["radius"], "radius2": params2["radius"]}
                    })
    print(f"--- Found {len(constraints)} Gear Joints ---")
    return constraints

def infer_cylindrical_joints(cylindrical_faces):
    """
    Infers Cylindrical Joints. Recognized by two coaxial cylinders where both rotation
    around and translation along the common axis are possible. This is a more general
    case than a revolute joint, where radii might not be identical.
    """
    constraints = []
    print("\n--- Inferring Cylindrical Joints ---")
    for i, face1 in enumerate(cylindrical_faces):
        for j, face2 in enumerate(cylindrical_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            # Check for coaxiality
            if are_coaxial(params1["axis"], params1["location"], params2["axis"], params2["location"]):
                # If it's not a revolute joint (radii are not close enough for a tight fit)
                # and there's a possibility of relative movement along the axis (e.g., one cylinder is longer)
                # This is a heuristic, a more robust check would involve checking lengths or clearances.
                # Added a check for significant difference in radii to distinguish from revolute.
                if not np.isclose(params1["radius"], params2["radius"], atol=RADIUS_TOLERANCE * 10): # Use a slightly larger tolerance to ensure it's not a revolute
                    print(f"  Detected potential Cylindrical Joint between {face1['part']} and {face2['part']}")
                    constraints.append({
                        "type": "cylindrical",
                        "parts": sorted([face1["part"], face2["part"]]),
                        "axis_location": params1["location"],
                        "axis_direction": params1["axis"],
                        "details": {"face1": face1["id"], "face2": face2["id"], "radius1": params1["radius"], "radius2": params2["radius"], "axis_location": params1["location"], "axis_direction": params1["axis"]}
                    })
    print(f"--- Found {len(constraints)} Cylindrical Joints ---")
    return constraints

def infer_planar_joints(planar_faces):
    """
    Infers Planar Joints. Recognized when two flat component surfaces slide in a common plane.
    Allows two translational degrees of freedom in the plane and one rotational degree of freedom
    perpendicular to the plane.
    """
    constraints = []
    print("\n--- Inferring Planar Joints ---")
    
    # Group planar faces by their normal direction (considering parallel and opposite normals)
    normal_groups = defaultdict(list)
    for face in planar_faces:
        normal = normalize_vector(np.array(face["parameters"]["normal"]))
        # Use a quantized normal to group parallel faces, considering both directions
        quantized_normal = tuple(np.round(normal / GEOMETRIC_TOLERANCE).astype(int))
        normal_groups[quantized_normal].append(face)
        normal_groups[tuple(np.round(-normal / GEOMETRIC_TOLERANCE).astype(int))].append(face)

    for normal_key, group_faces in normal_groups.items():
        for i, face1 in enumerate(group_faces):
            for j, face2 in enumerate(group_faces[i+1:]):
                if face1["part"] == face2["part"]: continue

                params1 = face1["parameters"]
                params2 = face2["parameters"]

                # Check if faces are parallel and coincident (or very close)
                if are_parallel(params1["normal"], params2["normal"]):
                    dist = abs(point_plane_distance(params1["location"], params2["location"], params2["normal"]))
                    if np.isclose(dist, 0, atol=DISTANCE_TOLERANCE):
                        # Further checks for planar joint:
                        # - Normals should be opposite (facing each other for contact)
                        if np.isclose(np.dot(normalize_vector(params1["normal"]),
                                            normalize_vector(params2["normal"])), -1.0, atol=ANGULAR_TOLERANCE):
                            print(f"  Detected potential Planar Joint between {face1['part']} and {face2['part']}")
                            constraints.append({
                                "type": "planar",
                                "parts": sorted([face1["part"], face2["part"]]),
                                "plane_normal": params1["normal"],
                                "plane_location": params1["location"],
                                "details": {"face1": face1["id"], "face2": face2["id"], "plane_normal": params1["normal"], "plane_location": params1["location"]}
                            })
    print(f"--- Found {len(constraints)} Planar Joints ---")
    return constraints

def infer_universal_joints(cylindrical_faces):
    """
    Infers Universal (Cardan) Joints. Characterized by two intersecting, usually orthogonal,
    rotational axes. Implies two rotational degrees of freedom.
    """
    constraints = []
    print("\n--- Inferring Universal Joints ---")
    
    # A Universal Joint is typically formed by two revolute joints with intersecting and perpendicular axes.
    # This requires identifying potential revolute axes first, then checking their relationships.

    # Step 1: Identify all potential revolute axes (coaxial cylinders with similar radii)
    potential_revolute_axes = []
    for i, face1 in enumerate(cylindrical_faces):
        for j, face2 in enumerate(cylindrical_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            if are_coaxial(params1["axis"], params1["location"], params2["axis"], params2["location"]):
                # A more robust check for universal joint would involve checking for actual physical connection
                # and not just coaxiality. For now, we'll assume coaxiality is enough for potential revolute axes.
                # The radii check is removed here to allow for more general coaxial cylinders to be considered.
                potential_revolute_axes.append({
                    "parts": sorted([face1["part"], face2["part"]]),
                    "axis_location": np.array(params1["location"]),
                    "axis_direction": normalize_vector(np.array(params1["axis"]))
                })
    
    # Step 2: Look for pairs of these potential revolute axes that form a Universal Joint
    # This involves finding three parts (A, B, C) where A-B has a revolute axis and B-C has another,
    # and these two axes intersect and are perpendicular.
    
    # Group potential revolute axes by part
    axes_by_part = defaultdict(list)
    for ax in potential_revolute_axes:
        for part in ax["parts"]:
            axes_by_part[part].append(ax)

    for part_b in axes_by_part.keys():
        for ax1 in axes_by_part[part_b]:
            for ax2 in axes_by_part[part_b]:
                if np.array_equal(ax1["axis_location"], ax2["axis_location"]) and np.array_equal(ax1["axis_direction"], ax2["axis_direction"]): continue # Same axis
                
                # Ensure the two axes involve different parts other than part_b
                parts_ax1 = set(ax1["parts"]) - {part_b}
                parts_ax2 = set(ax2["parts"]) - {part_b}
                if not parts_ax1 or not parts_ax2 or parts_ax1 == parts_ax2: continue

                # Check for intersection and perpendicularity
                # Calculate shortest distance between the two axes
                dist_axes = line_line_distance(ax1["axis_location"], ax1["axis_direction"],
                                               ax2["axis_location"], ax2["axis_direction"])
                
                if np.isclose(dist_axes, 0.0, atol=GEOMETRIC_TOLERANCE): # Axes intersect
                    if are_perpendicular(ax1["axis_direction"], ax2["axis_direction"]):
                        # Found a potential Universal Joint
                        # The parts involved are the unique parts from both axes
                        all_involved_parts = sorted(list(set(ax1["parts"]) | set(ax2["parts"]))) # Should be 3 parts
                        if len(all_involved_parts) == 3: # A-B, B-C
                            print(f"  Detected potential Universal Joint between {all_involved_parts}")
                            constraints.append({
                                "type": "universal",
                                "parts": all_involved_parts,
                                "axis1_location": ax1["axis_location"].tolist(),
                                "axis1_direction": ax1["axis_direction"].tolist(),
                                "axis2_location": ax2["axis_location"].tolist(),
                                "axis2_direction": ax2["axis_direction"].tolist(),
                                "details": {"axis1_parts": ax1["parts"], "axis2_parts": ax2["parts"]}
                            })
    print(f"--- Found {len(constraints)} Universal Joints ---")
    return constraints

def infer_ball_and_socket_joints(spherical_faces):
    """
    Infers Ball-and-Socket Joints from concentric spherical faces."""
    constraints = []
    print("\n--- Inferring Ball-and-Socket Joints ---")
    for i, face1 in enumerate(spherical_faces):
        for j, face2 in enumerate(spherical_faces[i+1:]):
            if face1["part"] == face2["part"]: continue

            params1 = face1["parameters"]
            params2 = face2["parameters"]

            # Check for concentricity (centers are the same)
            center1 = np.array(params1["center"])
            center2 = np.array(params2["center"])
            if np.allclose(center1, center2, atol=GEOMETRIC_TOLERANCE):
                # Check for matching radii (one fits into the other, or very close)
                # A ball joint implies one spherical surface fits into another.
                # So, radii should be very close or one slightly larger than the other.
                # Refined logic: one radius must be slightly larger than the other, and the larger one must be concave.
                is_ball_socket = False
                if np.isclose(params1["radius"], params2["radius"], atol=RADIUS_TOLERANCE):
                    is_ball_socket = True # Perfect fit, could be ball and socket
                elif params1["radius"] > params2["radius"] and params1.get("is_concave", False) and (params1["radius"] - params2["radius"]) < RADIUS_TOLERANCE * 10:
                    is_ball_socket = True # Larger is concave and close fit
                elif params2["radius"] > params1["radius"] and params2.get("is_concave", False) and (params2["radius"] - params1["radius"]) < RADIUS_TOLERANCE * 10:
                    is_ball_socket = True # Larger is concave and close fit

                if is_ball_socket:
                    print(f"  Detected potential Ball-and-Socket Joint between {face1['part']} and {face2['part']}")
                    constraints.append({
                        "type": "ball_and_socket",
                        "parts": sorted([face1["part"], face2["part"]]),
                        "center": params1["center"],
                        "details": {"face1": face1["id"], "face2": face2["id"], "radius1": params1["radius"], "radius2": params2["radius"]}
                    })
    print(f"--- Found {len(constraints)} Ball-and-Socket Joints ---")
    return constraints

# --- Post-Processing and Filtering ---

def filter_and_prioritize_constraints(constraints, detailed_geometry):
    """
    Filters redundant constraints and prioritizes more specific ones.
    For example, a fixed joint is more specific than a revolute joint.
    If two parts have a fixed joint, they shouldn't also have a revolute joint.
    """
    final_constraints = []
    # Create a set of part pairs that have been assigned a constraint
    constrained_pairs = set()

    # Prioritize constraint types (from most to least constrained)
    # Fixed (0 DOF), Gear (1 DOF, specific), Ball-and-Socket (3 DOF rot), Revolute (1 DOF rot),
    # Universal (2 DOF rot), Cylindrical (1 DOF rot + 1 DOF trans), Prismatic (1 DOF trans),
    # Planar (2 DOF trans + 1 DOF rot)
    priority = ["fixed", "gear", "ball_and_socket", "revolute", "universal", "cylindrical", "prismatic", "planar"]

    for constraint_type in priority:
        for const in [c for c in constraints if c["type"] == constraint_type]:
            pair = tuple(sorted(const["parts"]))
            if pair not in constrained_pairs:
                final_constraints.append(const)
                constrained_pairs.add(pair)

    return final_constraints

# --- Example Usage ---

if __name__ == '__main__':
    # This block demonstrates how to use the advanced inference script.
    # In a real application, `detailed_geometry` would be populated by a STEP file parser.

    # Example detailed_geometry structure (simplified for demonstration):
    # Each face should have a 'type' (e.g., 'Cylinder', 'Plane', 'Sphere') and 'parameters' dict.
    # 'parameters' should contain relevant geometric data like 'location', 'axis', 'radius', 'normal', 'center'.
    # 'id' is a unique identifier for the face.

    example_geometry = {
        "PartA": {
            "faces": [
                {"id": "A1", "type": "Cylinder", "parameters": {"location": [0,0,0], "axis": [0,0,1], "radius": 10}},
                {"id": "A2", "type": "Plane", "parameters": {"location": [0,0,0], "normal": [0,0,1]}},
                {"id": "A3", "type": "Sphere", "parameters": {"center": [50,0,0], "radius": 15, "is_concave": False}}
            ]
        },
        "PartB": {
            "faces": [
                {"id": "B1", "type": "Cylinder", "parameters": {"location": [0,0,0], "axis": [0,0,1], "radius": 10.000001}},
                {"id": "B2", "type": "Plane", "parameters": {"location": [0,0,0], "normal": [0,0,-1]}},
                {"id": "B3", "type": "Sphere", "parameters": {"center": [50,0,0], "radius": 15.000001, "is_concave": True}}
            ]
        },
        "PartC": {
            "faces": [
                {"id": "C1", "type": "Cylinder", "parameters": {"location": [10,0,0], "axis": [0,1,0], "radius": 5}},
                {"id": "C2", "type": "Cylinder", "parameters": {"location": [10,0,0], "axis": [1,0,0], "radius": 5}}
            ]
        }
    }

    # inferred_constraints = infer_kinematic_constraints_advanced(example_geometry)
    # for constraint in inferred_constraints:
    #     print(constraint)



