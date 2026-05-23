"""Analyze basicmodel.3dm edges and surfaces."""
import os, sys
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''

import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\basicmodel.3dm')
brep = model.Objects[0].Geometry

print(f'Edges: {len(brep.Edges)}')
print()

for j in range(len(brep.Edges)):
    e = brep.Edges[j]
    a = e.PointAtStart
    b = e.PointAtEnd
    d = e.Domain(0)
    mid = e.PointAt((d.T0 + d.T1) / 2.0)
    dy = abs(a.Y - b.Y)
    tag = 'XZ_ARCH' if dy < 0.01 else 'Y_EDGE'
    print(f'  Edge[{j}]: {tag}')
    print(f'    S=({a.X:.3f},{a.Y:.3f},{a.Z:.3f})  M=({mid.X:.3f},{mid.Y:.3f},{mid.Z:.3f})  E=({b.X:.3f},{b.Y:.3f},{b.Z:.3f})')
print()

print('=== Brep Surfaces ===')
for k in range(len(brep.Surfaces)):
    srf = brep.Surfaces[k]
    du = srf.Domain(0); dv = srf.Domain(1)
    print(f'  Surface[{k}]: {type(srf).__name__}  U=[{du.T0:.2f},{du.T1:.2f}] V=[{dv.T0:.2f},{dv.T1:.2f}]')
    # Sample 5x5 grid
    for vi in range(3):
        vfrac = vi / 2.0
        v = dv.T0 + vfrac*(dv.T1-dv.T0)
        pts = []
        for ui in range(5):
            ufrac = ui / 4.0
            u = du.T0 + ufrac*(du.T1-du.T0)
            pt = srf.PointAt(u, v)
            pts.append((pt.X, pt.Y, pt.Z))
        print(f'    V={vfrac:.1f}: X[{pts[0][0]:.2f}..{pts[4][0]:.2f}] Z[{min(p[2] for p in pts):.2f}..{max(p[2] for p in pts):.2f}]')
