"""Analyze Brep geometry from object.3dm."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')

for i, obj in enumerate(model.Objects):
    brep = obj.Geometry
    gtype = type(brep).__name__
    print(f'=== Arch {i} ({gtype}) ===')
    
    # Edge count
    try:
        n_edges = len(brep.Edges)
        print(f'  Edges: {n_edges}')
    except Exception as e:
        print(f'  Edges error: {e}')
        continue
    
    n_faces = len(brep.Faces) if hasattr(brep.Faces, '__len__') else 0
    print(f'  Faces: {n_faces}')
    
    # List edges
    for j in range(n_edges):
        edge = brep.Edges[j]
        curve = edge.EdgeCurve
        if curve is None:
            print(f'    Edge[{j}]: no curve')
            continue
        ps = curve.PointAtStart
        pe = curve.PointAtEnd
        mid_t = curve.Domain.ParameterAt(0.5)
        pm = curve.PointAt(mid_t)
        ok, length = curve.TryGetLength()
        ls = f'{length:.3f}' if ok else '?'
        print(f'    Edge[{j}]: L={ls}  '
              f'S=({ps.X:.3f},{ps.Y:.3f},{ps.Z:.3f})  '
              f'M=({pm.X:.3f},{pm.Y:.3f},{pm.Z:.3f})  '
              f'E=({pe.X:.3f},{pe.Y:.3f},{pe.Z:.3f})')
    
    # BBox
    bbox = brep.BoundingBox
    print(f'  BBox: X=[{bbox.Min.X:.3f},{bbox.Max.X:.3f}]  '
          f'Y=[{bbox.Min.Y:.3f},{bbox.Max.Y:.3f}]  '
          f'Z=[{bbox.Min.Z:.3f},{bbox.Max.Z:.3f}]')
    
    print()
