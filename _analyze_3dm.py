"""Analyze object.3dm geometry structure."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')
print(f'Object count: {len(model.Objects)}')
print()

for i, obj in enumerate(model.Objects):
    geo = obj.Geometry
    if geo is None:
        print(f'  [{i}] No geometry')
        continue
    gtype = type(geo).__name__
    aname = getattr(obj.Attributes, 'Name', '') or ''
    print(f'  [{i}] Type: {gtype}, Name: "{aname}"')
    
    bbox = getattr(geo, 'BoundingBox', None)
    if bbox and not isinstance(bbox, (int, float)):
        try:
            bb = bbox
            print(f'       BBox: X[{bb.Min.X:.2f}, {bb.Max.X:.2f}] Y[{bb.Min.Y:.2f}, {bb.Max.Y:.2f}] Z[{bb.Min.Z:.2f}, {bb.Max.Z:.2f}]')
        except:
            pass
    
    # Mesh analysis
    verts = getattr(geo, 'Vertices', None)
    if verts is not None and hasattr(verts, 'Count') and verts.Count > 0:
        nv = verts.Count
        nf = getattr(geo, 'Faces', None)
        nfc = nf.Count if nf else 0
        print(f'       Mesh: {nv} verts, {nfc} faces')
        heights = [verts[j].Z for j in range(nv)]
        print(f'       Z: [{min(heights):.3f}, {max(heights):.3f}]')
        
        # Analyze cross-sections at different Y positions
        pts = [(verts[j].X, verts[j].Y, verts[j].Z) for j in range(nv)]
        ys = sorted(set(round(p[1], 3) for p in pts))
        print(f'       Y levels: {len(ys)}')
        
        # Check first 2 Y levels for varying Z at same X
        for y in ys[:2]:
            at_y = [p for p in pts if abs(p[1] - y) < 0.01]
            if at_y:
                xs_at_y = sorted(set(round(p[0], 2) for p in at_y))
                zs_at_y = [p[2] for p in at_y]
                print(f'         Y={y:.3f}: Xs={min(xs_at_y):.2f}-{max(xs_at_y):.2f}, Z=[{min(zs_at_y):.3f}, {max(zs_at_y):.3f}], {len(at_y)} pts')
        
        # Check last 2 Y levels
        for y in ys[-2:]:
            at_y = [p for p in pts if abs(p[1] - y) < 0.01]
            if at_y:
                xs_at_y = sorted(set(round(p[0], 2) for p in at_y))
                zs_at_y = [p[2] for p in at_y]
                print(f'         Y={y:.3f}: Xs={min(xs_at_y):.2f}-{max(xs_at_y):.2f}, Z=[{min(zs_at_y):.3f}, {max(zs_at_y):.3f}], {len(at_y)} pts')
    
    # Curve analysis
    if hasattr(geo, 'PointAtStart'):
        ps = geo.PointAtStart
        pe = geo.PointAtEnd
        print(f'       Start: ({ps.X:.3f}, {ps.Y:.3f}, {ps.Z:.3f})')
        print(f'       End:   ({pe.X:.3f}, {pe.Y:.3f}, {pe.Z:.3f})')
        if hasattr(geo, 'TryGetLength'):
            ok, length = geo.TryGetLength()
            if ok:
                print(f'       Length: {length:.3f}')

    # Surface analysis
    if hasattr(geo, 'SurfaceCount') and geo.SurfaceCount > 0:
        print(f'       Surfaces: {geo.SurfaceCount}')
    if hasattr(geo, 'IsSurface'):
        print(f'       IsSurface: {geo.IsSurface}')
    
    print()
