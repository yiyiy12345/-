"""Analyze Brep geometry - explore attribute names."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')
brep = model.Objects[0].Geometry

print('Brep attributes:')
for attr in dir(brep):
    if not attr.startswith('_'):
        print(f'  {attr}')

print('\n=== Edge[0] attributes ===')
edge = brep.Edges[0]
for attr in dir(edge):
    if not attr.startswith('_'):
        print(f'  {attr}')

print('\n=== Try edge curve ===')
if hasattr(edge, 'DuplicateCurve'):
    c = edge.DuplicateCurve()
    print(f'  DuplicateCurve: {type(c).__name__}')
    ps = c.PointAtStart
    pe = c.PointAtEnd
    print(f'  Start: ({ps.X:.3f}, {ps.Y:.3f}, {ps.Z:.3f})')
    print(f'  End:   ({pe.X:.3f}, {pe.Y:.3f}, {pe.Z:.3f})')
    ok, length = c.TryGetLength()
    print(f'  Length: {length:.3f}' if ok else 'Length: ?')
    
    # Sample mid
    mid_t = c.Domain.ParameterAt(0.5)
    pm = c.PointAt(mid_t)
    print(f'  Mid:   ({pm.X:.3f}, {pm.Y:.3f}, {pm.Z:.3f})')

print('\n=== All 4 edges ===')
for j in range(4):
    e = brep.Edges[j]
    c = e.DuplicateCurve()
    ps = c.PointAtStart
    pe = c.PointAtEnd
    mid_t = c.Domain.ParameterAt(0.5)
    pm = c.PointAt(mid_t)
    ok, length = c.TryGetLength()
    ls = f'{length:.3f}' if ok else '?'
    print(f'  Edge[{j}]: L={ls}  '
          f'S=({ps.X:.3f},{ps.Y:.3f},{ps.Z:.3f})  '
          f'M=({pm.X:.3f},{pm.Y:.3f},{pm.Z:.3f})  '
          f'E=({pe.X:.3f},{pe.Y:.3f},{pe.Z:.3f})')

print('\n=== BBox ===')
bbox = brep.BoundingBox
print(f'  X=[{bbox.Min.X:.3f}, {bbox.Max.X:.3f}]')
print(f'  Y=[{bbox.Min.Y:.3f}, {bbox.Max.Y:.3f}]')
print(f'  Z=[{bbox.Min.Z:.3f}, {bbox.Max.Z:.3f}]')
