
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone, IFSelect_ItemsByEntity
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Solid, TopoDS_Shell, TopoDS_Face, TopoDS_Wire, TopoDS_Edge, TopoDS_Vertex
from OCC.Core.TopAbs import TopAbs_COMPOUND, TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCC.Core.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus, GeomAbs_BSplineSurface, GeomAbs_BezierSurface, GeomAbs_SurfaceOfRevolution, GeomAbs_SurfaceOfExtrusion, GeomAbs_Line, GeomAbs_Circle, GeomAbs_Ellipse, GeomAbs_Parabola, GeomAbs_Hyperbola, GeomAbs_BSplineCurve, GeomAbs_BezierCurve
from OCC.Core.Geom import Geom_Line, Geom_Circle, Geom_Ellipse, Geom_Parabola, Geom_Hyperbola, Geom_BSplineCurve, Geom_BezierCurve
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.gp import gp_Trsf, gp_Vec, gp_Pnt, gp_Dir
from OCC.Core.TDocStd import TDocStd_Document
from OCC.Core.XCAFDoc import XCAFDoc_DocumentTool
from OCC.Core.STEPCAFControl import STEPCAFControl_Reader
from OCC.Core.TDF import TDF_LabelSequence, TDF_Label

def parse_step_file(step_file_path):
    """
    Parses a STEP file and returns a dictionary of parts (TopoDS_Shape) with their transformations and original names.
    This version uses XCAFDoc to traverse the assembly structure and extract all sub-shapes.
    """
    doc = TDocStd_Document("step_doc")
    step_reader = STEPCAFControl_Reader()
    step_reader.SetColorMode(True)
    step_reader.SetLayerMode(True)
    step_reader.SetNameMode(True)
    step_reader.SetMatMode(True)
    step_reader.SetGDTMode(True)

    status = step_reader.ReadFile(step_file_path)
    if status != IFSelect_RetDone:
        print(f"Error: Cannot read STEP file {step_file_path}")
        return {}

    step_reader.Transfer(doc)

    shape_tool = XCAFDoc_DocumentTool.ShapeTool(doc.Main())
    
    parts_data = {}

    def _get_sub_shapes(label, current_location):
        nonlocal parts_data

        # Get the shape associated with the label
        shape = shape_tool.GetShape(label)
        name = label.GetLabelName()

        # Get the location of the current label relative to its parent
        label_location = shape_tool.GetLocation(label)
        # Combine with the accumulated location from parent
        new_location = current_location.Multiplied(label_location)

        # If it's an assembly, recurse into its components
        if shape_tool.IsAssembly(label):
            l_c = TDF_LabelSequence()
            shape_tool.GetComponents(label, l_c)
            for i in range(l_c.Length()):
                component_label = l_c.Value(i + 1)
                if shape_tool.IsReference(component_label):
                    referred_label = TDF_Label()
                    shape_tool.GetReferredShape(component_label, referred_label)
                    _get_sub_shapes(referred_label, new_location)
                else:
                    # Handle direct components (not references)
                    _get_sub_shapes(component_label, new_location)

        # If it's a simple shape (part), add it to parts_data
        elif shape_tool.IsSimpleShape(label):
            if not shape.IsNull() and name:
                # Apply the final accumulated transformation to the shape
                transformed_shape = shape.Located(new_location)
                trsf = transformed_shape.Location().Transformation()

                parts_data[name] = {
                    "shape": transformed_shape,
                    "transform": {
                        "translation": [trsf.TranslationPart().X(), trsf.TranslationPart().Y(), trsf.TranslationPart().Z()],
                        "rotation": [trsf.GetRotation().X(), trsf.GetRotation().Y(), trsf.GetRotation().Z(), trsf.GetRotation().W()],
                        "scale": [trsf.ScaleFactor(), trsf.ScaleFactor(), trsf.ScaleFactor()]
                    }
                }

    # Start traversal from free shapes (root components)
    root_labels = TDF_LabelSequence()
    shape_tool.GetFreeShapes(root_labels)
    for i in range(root_labels.Length()):
        root_label = root_labels.Value(i + 1)
        _get_sub_shapes(root_label, TopLoc_Location()) # Start with identity location

    return parts_data

def analyze_shape_structure(shape):
    """
    Analyzes the topological structure of a TopoDS_Shape and returns counts of sub-shapes.
    """
    explorer_compound = TopExp_Explorer(shape, TopAbs_COMPOUND)
    explorer_solid = TopExp_Explorer(shape, TopAbs_SOLID)
    explorer_shell = TopExp_Explorer(shape, TopAbs_SHELL)
    explorer_face = TopExp_Explorer(shape, TopAbs_FACE)
    explorer_wire = TopExp_Explorer(shape, TopAbs_WIRE)
    explorer_edge = TopExp_Explorer(shape, TopAbs_EDGE)
    explorer_vertex = TopExp_Explorer(shape, TopAbs_VERTEX)

    structure = {
        "compounds": [],
        "solids": [],
        "shells": [],
        "faces": [],
        "wires": [],
        "edges": [],
        "vertices": []
    }

    while explorer_compound.More():
        structure["compounds"].append(explorer_compound.Current())
        explorer_compound.Next()
    while explorer_solid.More():
        structure["solids"].append(explorer_solid.Current())
        explorer_solid.Next()
    while explorer_shell.More():
        structure["shells"].append(explorer_shell.Current())
        explorer_shell.Next()
    while explorer_face.More():
        structure["faces"].append(explorer_face.Current())
        explorer_face.Next()
    while explorer_wire.More():
        structure["wires"].append(explorer_wire.Current())
        explorer_wire.Next()
    while explorer_edge.More():
        structure["edges"].append(explorer_edge.Current())
        explorer_edge.Next()
    while explorer_vertex.More():
        structure["vertices"].append(explorer_vertex.Current())
        explorer_vertex.Next()

    return structure

def get_face_geometry_info(face):
    """
    Analyzes a TopoDS_Face and returns its geometric type and relevant parameters.
    """
    face_adaptor = BRepAdaptor_Surface(face, True)
    surface_type = face_adaptor.GetType()
    
    GEOM_ABS_TYPE_MAP = {
        GeomAbs_Plane: "Plane",
        GeomAbs_Cylinder: "Cylinder",
        GeomAbs_Cone: "Cone",
        GeomAbs_Sphere: "Sphere",
        GeomAbs_Torus: "Torus",
        # Add other types as needed
    }
    geometry_info = {
        "type": GEOM_ABS_TYPE_MAP.get(surface_type, "Unknown"),
        "parameters": {}
    }

    if surface_type == GeomAbs_Plane:
        gp_pln = face_adaptor.Plane()
        location = gp_pln.Location()
        normal = gp_pln.Axis().Direction()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "normal": [normal.X(), normal.Y(), normal.Z()]
        }
    elif surface_type == GeomAbs_Cylinder:
        gp_cyl = face_adaptor.Cylinder()
        location = gp_cyl.Location()
        axis = gp_cyl.Axis().Direction()
        radius = gp_cyl.Radius()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "axis": [axis.X(), axis.Y(), axis.Z()],
            "radius": radius
        }
    elif surface_type == GeomAbs_Cone:
        gp_cone = face_adaptor.Cone()
        location = gp_cone.Location()
        axis = gp_cone.Axis().Direction()
        radius = gp_cone.RefRadius() # Use RefRadius instead of Radius1
        half_angle = gp_cone.SemiAngle() # Use SemiAngle instead of HalfAngle
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "axis": [axis.X(), axis.Y(), axis.Z()],
            "radius": radius,
            "half_angle": half_angle
        }
    elif surface_type == GeomAbs_Sphere:
        gp_sphere = face_adaptor.Sphere()
        location = gp_sphere.Location()
        radius = gp_sphere.Radius()
        geometry_info["parameters"] = {
            "center": [location.X(), location.Y(), location.Z()],
            "radius": radius
        }
    elif surface_type == GeomAbs_Torus:
        gp_torus = face_adaptor.Torus()
        location = gp_torus.Location()
        axis = gp_torus.Axis().Direction()
        major_radius = gp_torus.MajorRadius()
        minor_radius = gp_torus.MinorRadius()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "axis": [axis.X(), axis.Y(), axis.Z()],
            "major_radius": major_radius,
            "minor_radius": minor_radius
        }
    # Add more surface types as needed
    
    return geometry_info

def get_edge_geometry_info(edge):
    """
    Analyzes a TopoDS_Edge and returns its geometric type and relevant parameters.
    """
    edge_adaptor = BRepAdaptor_Curve(edge)
    curve_type = edge_adaptor.GetType()
    
    GEOM_ABS_CURVE_TYPE_MAP = {
        GeomAbs_Line: "Line",
        GeomAbs_Circle: "Circle",
        GeomAbs_Ellipse: "Ellipse",
        GeomAbs_Parabola: "Parabola",
        GeomAbs_Hyperbola: "Hyperbola",
        GeomAbs_BSplineCurve: "BSplineCurve",
        GeomAbs_BezierCurve: "BezierCurve",
    }
    geometry_info = {
        "type": GEOM_ABS_CURVE_TYPE_MAP.get(curve_type, "Unknown"),
        "parameters": {}
    }

    if curve_type == GeomAbs_Line:
        gp_line = edge_adaptor.Line()
        location = gp_line.Location()
        direction = gp_line.Direction()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "direction": [direction.X(), direction.Y(), direction.Z()]
        }
    elif curve_type == GeomAbs_Circle:
        gp_circle = edge_adaptor.Circle()
        location = gp_circle.Location()
        axis = gp_circle.Axis().Direction()
        radius = gp_circle.Radius()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "axis": [axis.X(), axis.Y(), axis.Z()],
            "radius": radius
        }
    elif curve_type == GeomAbs_Ellipse:
        gp_ellipse = edge_adaptor.Ellipse()
        location = gp_ellipse.Location()
        major_axis = gp_ellipse.MajorRadius()
        minor_axis = gp_ellipse.MinorRadius()
        geometry_info["parameters"] = {
            "location": [location.X(), location.Y(), location.Z()],
            "major_axis": major_axis,
            "minor_axis": minor_axis
        }
    # Add more curve types as needed

    return geometry_info

def extract_detailed_geometry(parts_with_transforms):
    """
    Extracts detailed geometric information for faces and edges of each part.
    """
    detailed_geometry = {}
    for part_name, data in parts_with_transforms.items():
        shape = data["shape"]
        detailed_geometry[part_name] = {
            "faces": [],
            "edges": [],
            "transform": data["transform"]
        }
        
        # Extract face geometry
        face_explorer = TopExp_Explorer(shape, TopAbs_FACE)
        face_id = 0
        while face_explorer.More():
            face = face_explorer.Current()
            if face.ShapeType() == TopAbs_FACE:
                face_info = get_face_geometry_info(face)
                face_info["id"] = f"{part_name}_Face_{face_id}"
                detailed_geometry[part_name]["faces"].append(face_info)
                face_id += 1
            face_explorer.Next()
            
        # Extract edge geometry
        edge_explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        edge_id = 0
        while edge_explorer.More():
            edge = edge_explorer.Current()
            if edge.ShapeType() == TopAbs_EDGE:
                edge_info = get_edge_geometry_info(edge)
                edge_info["id"] = f"{part_name}_Edge_{edge_id}"
                detailed_geometry[part_name]["edges"].append(edge_info)
                edge_id += 1
            edge_explorer.Next()
            
    return detailed_geometry


if __name__ == '__main__':
    # Example usage
    step_file = 'ens.step'
    parts_data = parse_step_file(step_file)
    
    if parts_data:
        for part_name, data in parts_data.items():
            print(f"\nAnalyzing part: {part_name}")
            print(f"  Transform: {data['transform']}")
            structure = analyze_shape_structure(data['shape'])
            for shape_type, shapes in structure.items():
                if shapes:
                    print(f"  {shape_type.capitalize()}: {len(shapes)}")
            
            detailed_geom = extract_detailed_geometry({part_name: data})
            for face_info in detailed_geom[part_name]["faces"]:
                print(f"    Face Type: {face_info['type']}, Parameters: {face_info['parameters']}")
            for edge_info in detailed_geom[part_name]["edges"]:
                print(f"    Edge Type: {edge_info['type']}, Parameters: {edge_info['parameters']}")

    else:
        print("No parts found or error parsing STEP file.")





