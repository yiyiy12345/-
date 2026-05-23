"""Analyze basicmodel.3dm structure."""
import os, sys
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''

import rhino3dm
import numpy as np

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\basicmodel.3dm')
print(f'Object count: {len(model.Objects)}')
print()

for i, obj in enumerate(model.Objects):
    geo = obj.Geometry
    gtype = type(geo).__name__
    aname = getattr(obj.Attributes, 'Name', '') or ''
    print(f'  [{i}] Type: {gtype}, Name: "{aname}"')
    
    bbox = geo.GetBoundingBox()
    print(f'       BBox: X=[{bbox.Min.X:.3f},{bbox.Max.X:.3f}]  Y=[{bbox.Min.Y:.3f},{bbox.Max.Y:.3f}]  Z=[{bbox.Min.Z:.3f},{bbox.Max.Z:.3f}]')
    
    if hasattr(geo, 'Vertices') and geo.Vertices and hasattr(geo.Vertices, 'Count') and geo.Vertices.Count > 0:
        verts = geo.Vertices
        nv = verts.Count
        faces = getattr(geo, 'Faces', None)
        nf = faces.Count if faces else 0
        print(f'       Mesh: {nv} verts, {nf} faces')
        heights = [verts[j].Z for j in range(nv)]
        print(f'       Z range: [{min(heights):.3f}, {max(heights):.3f}]')
        
        # Check for multiple mesh pieces
        if hasattr(geo, 'FaceNormals') and geo.FaceNormals:
            print(f'       Has face normals')
        
    elif hasattr(geo, 'Edges'):
        from collections import Counter
        edge_y_ranges = []
        for j in range(len(geo.Edges)):
            e = geo.Edges[j]
            a = e.PointAtStart
            b = e.PointAtEnd
            dy = abs(a.Y - b.Y)
            if dy < 0.01:
                edge_y_ranges.append(('XZ', a.Y, a.Z, b.Z))
            else:
                edge_y_ranges.append(('Y', a.Y, b.Y, a.Z))
        
        y_vals = sorted(set(round(p[1], 2) for p in [(e.PointAtStart.Y, 0) for e in geo.Edges]))
        print(f'       Edges: {len(geo.Edges)}')
        
    # Check for mesh from Brep
    if gtype == 'Brep' and hasattr(geo, 'Faces'):
        nf = len(geo.Faces)
        print(f'       Brep faces: {nf}')

print()
print('=== Check for mesh content ===')
for i, obj in enumerate(model.Objects):
    geo = obj.Geometry
    gtype = type(geo).__name__
    
    # Try to get mesh from Brep
    if gtype == 'Brep':
        # Extract mesh
        import rhino3dm as r3d
        mesh = r3d.Mesh()
        try:
            for f in range(len(geo.Faces)):
                face = geo.Faces[f]
                # Try to get mesh from face
                pass
        except:
            pass
    
    if gtype == 'Mesh' or (hasattr(geo, 'Vertices') and hasattr(geo.Vertices, 'Count')):
        print(f'  Object[{i}] is a {gtype}')
        verts = geo.Vertices if gtype == 'Mesh' else None
        if verts:
            pts = [(verts[j].X, verts[j].Y, verts[j].Z) for j in range(verts.Count)]
            ys = sorted(set(round(p[1], 2) for p in pts))
            print(f'    Y levels: {len(ys)}, range [{min(ys)}, {max(ys)}]')
            xs = [p[0] for p in pts]
            print(f'    X range: [{min(xs):.3f}, {max(xs):.3f}]')
