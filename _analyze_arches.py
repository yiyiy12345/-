"""Analyze all 8 arch Brep edge curves."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')

for i in range(8):
    brep = model.Objects[i].Geometry
    bbox = brep.BoundingBox
    print(f'=== Arch[{i}] ===')
    print(f'  BBox: X=[{bbox.Min.X:.3f},{bbox.Max.X:.3f}]  '
          f'Y=[{bbox.Min.Y:.3f},{bbox.Max.Y:.3f}]  '
          f'Z=[{bbox.Min.Z:.3f},{bbox.Max.Z:.3f}]')
    
    for j in range(4):
        e = brep.Edges[j]
        ps = e.PointAtStart
        pe = e.PointAtEnd
        pm = e.PointAt(e.Domain.ParameterAt(0.5))
        
        # Determine direction
        dx = abs(ps.X - pe.X)
        dy = abs(ps.Y - pe.Y)
        dz = abs(ps.Z - pe.Z)
        
        if dy < 0.01:
            # XZ curve (arch profile)
            print(f'    Edge[{j}]: ARCH  '
                  f'S=({ps.X:.3f},{ps.Y:.3f},{ps.Z:.3f})  '
                  f'M=({pm.X:.3f},{pm.Y:.3f},{pm.Z:.3f})  '
                  f'E=({pe.X:.3f},{pe.Y:.3f},{pe.Z:.3f})')
        else:
            # Y-direction (extrusion edge)
            print(f'    Edge[{j}]: EDGE  '
                  f'S=({ps.X:.3f},{ps.Y:.3f},{ps.Z:.3f})  '
                  f'M=({pm.X:.3f},{pm.Y:.3f},{pm.Z:.3f})  '
                  f'E=({pe.X:.3f},{pe.Y:.3f},{pe.Z:.3f})')
    
    print()
