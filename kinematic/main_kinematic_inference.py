# -*- coding: utf-8 -*-
"""
Main script for Kinematic Constraint Inference from STEP files.

This script integrates the STEP file parsing capabilities with the advanced
kinematic constraint inference algorithms to provide a comprehensive tool
for analyzing mechanical assemblies and outputting detailed constraint information.
"""

import json
import sys
import os
import numpy as np # Import numpy

# Add the directory containing the parser and inference modules to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from step_parser import parse_step_file, extract_detailed_geometry
from constraint_inference_advanced import infer_kinematic_constraints_advanced

def generate_constraint_description(constraint):
    """
    Generates a detailed natural language description for a given constraint.
    """
    desc = f"Constraint type: {constraint['type']}. "
    parts = " and ".join(constraint['parts'])
    desc += f"Affects parts: {parts}. "

    if constraint['type'] == "revolute":
        desc += f"This constraint allows rotation around a common axis. Axis location: {np.round(constraint['axis_location'], 3).tolist()}, Axis direction: {np.round(constraint['axis_direction'], 3).tolist()}."
    elif constraint['type'] == "prismatic":
        desc += f"This constraint allows linear motion (translation) along a specific direction. Motion direction: {np.round(constraint['axis_direction'], 3).tolist()}."
        if "distance" in constraint["details"]:
            desc += f" Distance between contacting surfaces: {np.round(constraint['details']['distance'], 5)}."
    elif constraint['type'] == "fixed":
        desc += f"This constraint rigidly connects the parts, preventing any relative motion between them. Number of coincident faces: {constraint['details']['coincident_face_count']}."
    elif constraint['type'] == "gear":
        desc += f"This constraint represents a gear coupling between parts. Gear ratio: {np.round(constraint['gear_ratio'], 3)}. First gear axis: {np.round(constraint['axis1']['location'], 3).tolist()}, Second gear axis: {np.round(constraint['axis2']['location'], 3).tolist()}."
    elif constraint['type'] == "cylindrical":
        desc += f"This constraint allows both rotation and translation along a common axis. Axis location: {np.round(constraint['axis_location'], 3).tolist()}, Axis direction: {np.round(constraint['axis_direction'], 3).tolist()}."
        if "radius1" in constraint["details"] and "radius2" in constraint["details"]:
            desc += f" Involved radii: {np.round(constraint['details']['radius1'], 3)} and {np.round(constraint['details']['radius2'], 3)}."
    elif constraint['type'] == "planar":
        desc += f"This constraint allows two translational and one rotational degree of freedom within a common plane. Plane normal direction: {np.round(constraint['plane_normal'], 3).tolist()}."
    elif constraint['type'] == "universal":
        desc += f"This constraint represents a universal (Cardan) joint, allowing two rotational degrees of freedom around two intersecting and approximately perpendicular axes. First axis: {np.round(constraint['axis1_direction'], 3).tolist()}, Second axis: {np.round(constraint['axis2_direction'], 3).tolist()}."
    elif constraint['type'] == "ball_and_socket":
        desc += f"This constraint represents a ball-and-socket joint, allowing three rotational degrees of freedom around a common center point. Joint center: {np.round(constraint['center'], 3).tolist()}."
    else:
        desc += "No detailed description available for this constraint type."
    
    return desc

def main(step_file_path, output_json_path="constraints.json"):
    print(f"Starting STEP file analysis: {step_file_path}")
    
    # 1. Parse the STEP file
    parts_data = parse_step_file(step_file_path)
    if not parts_data:
        print(f"Error: No parts found in STEP file or parsing error: {step_file_path}")
        return

    # 2. Extract detailed geometry for each part
    detailed_geometry = extract_detailed_geometry(parts_data)
    if not detailed_geometry:
        print("Error: No detailed geometric information extracted.")
        return
    print(f"Detailed Geometry Extracted (first 500 chars):\n {str(detailed_geometry)[:500]}")
    # print(json.dumps(detailed_geometry, indent=2)) # Uncomment for full debug

    # 3. Infer kinematic constraints
    print("Inferring kinematic constraints...")
    inferred_constraints = infer_kinematic_constraints_advanced(detailed_geometry)


    # 4. Format output with detailed descriptions
    output_data = []
    for constraint in inferred_constraints:
        constraint_with_desc = constraint.copy()
        constraint_with_desc["description"] = generate_constraint_description(constraint)
        output_data.append(constraint_with_desc)

    # 5. Save to JSON file
    try:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        print(f"Successfully saved inferred constraints to: {output_json_path}")
    except Exception as e:
        print(f"Error while saving JSON file: {e}")



if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main_kinematic_inference.py <STEP_file_path> [output_JSON_file_path]")
        # Example usage with a dummy STEP file for testing
        # For actual use, replace \'dummy.step\' with your STEP file path
        # main("dummy.step", "output_constraints.json")
    else:
        step_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else "constraints.json"
        main(step_file, output_file)


