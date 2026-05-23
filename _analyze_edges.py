"""Analyze Brep edge curves from object.3dm."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')

for i, obj in enumerate(model.Objects):
    brep = obj.Geometry
    if not hasattr(brep, 'Edges'):
        continue
    
    print(f'=== Arch {i} ===')
    print(f'  Edges: {brep.Edges.Count}')
    print(f'  Faces: {brep.Faces.Count}')
    
    for j, edge in enumerate(brep.Edges):
        # Get edge curve
        curve = edge.EdgeCurve
        if curve is None:
            continue
        
        ps = curve.PointAtStart
        pe = curve.PointAtEnd
        
        ok, length = curve.TryGetLength()
        length_str = f'{length:.3f}' if ok else '?'
        
        # Sample midpoint height
        mid_param = curve.Domain.ParameterAt(0.5)
        pm = curve.PointAt(mid_param)
        
        print(f'    Edge[{j}]: L={length_str}, '
              f'Start=({ps.X:.3f}, {ps.Y:.3f}, {ps.Z:.3f}) '
              f'Mid=({pm.X:.3f}, {pm.Y:.3f}, {pm.Z:.3f}) '
              f'End=({pe.X:.3f}, {pe.Y:.3f}, {pe.Z:.3f})')
    
    # Also check face edges
    print(f'  Face edges (trimmed):')
    for j, face in enumerate(brep.Faces):
        loop_count = face.Loops.Count if hasattr(face, 'Loops') and face.Loops else 0
        print(f'    Face[{j}]: {loop_count} loops')
        if hasattr(face, 'OuterLoop') and face.OuterLoop:
            outer = face.OuterLoop
            print(f'      OuterLoop: {outer.TrimCount} trims')
    
    print()
