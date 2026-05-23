"""Analyze all 8 arch Brep edge curves."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')

for i in range(8):
    brep = model.Objects[i].Geometry
    bbox = brep.GetBoundingBox()
    print(f'=== Arch[{i}] ===')
    print(f'  BBox: X=[{bbox.Min.X:.3f},{bbox.Max.X:.3f}]  '
          f'Y=[{bbox.Min.Y:.3f},{bbox.Max.Y:.3f}]  '
          f'Z=[{bbox.Min.Z:.3f},{bbox.Max.Z:.3f}]')
    
    arch_curves = []
    for j in range(4):
        e = brep.Edges[j]
        ps = e.PointAtStart
        pe = e.PointAtEnd
        pm = e.PointAt(e.Domain.ParameterAt(0.5))
        
        dy = abs(ps.Y - pe.Y)
        label = 'ARCH' if dy < 0.01 else 'EDGE'
        print(f'    Edge[{j}]: {label}  '
              f'S=({ps.X:.3f},{ps.Y:.3f},{ps.Z:.3f})  '
              f'M=({pm.X:.3f},{pm.Y:.3f},{pm.Z:.3f})  '
              f'E=({pe.X:.3f},{pe.Y:.3f},{pe.Z:.3f})')
        
        if dy < 0.01:
            arch_curves.append((j, pm.Z, e))
    
    if len(arch_curves) >= 2:
        arch_curves.sort(key=lambda x: x[1])
        for idx, (ej, mz, e) in enumerate(arch_curves):
            print(f'    >> Arch edge[{ej}]: mid Z={mz:.3f} ({"bottom" if idx==0 else "top"})')
    
    print()
