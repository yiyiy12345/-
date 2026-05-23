"""Analyze underlying surface of Brep face."""
import rhino3dm

model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\object.3dm')
brep = model.Objects[0].Geometry

# Surfaces
print(f'Brep Surfaces: {len(brep.Surfaces)}')
for k in range(len(brep.Surfaces)):
    srf = brep.Surfaces[k]
    print(f'  Surface[{k}]: {type(srf).__name__}')
    
    domU = srf.DomainU
    domV = srf.DomainV
    print(f'    DomainU: {domU}')
    print(f'    DomainV: {domV}')
    
    # Evaluate at UV grid points
    for uf, vf, lbl in [(0,0,'U0V0'), (0.5,0,'UmidV0'), (1,0,'U1V0'),
                         (0,0.5,'U0Vmid'), (0.5,0.5,'UmidVmid'), (1,0.5,'U1Vmid'),
                         (0,1,'U0V1'), (0.5,1,'UmidV1'), (1,1,'U1V1')]:
        try:
            du = domU[0] + uf*(domU[1]-domU[0])
            dv = domV[0] + vf*(domV[1]-domV[0])
            pt = srf.PointAt(du, dv)
            print(f'      ({lbl}): ({pt.X:.3f}, {pt.Y:.3f}, {pt.Z:.3f})')
        except Exception as ex:
            print(f'      ({lbl}): ERROR {ex}')
    
    # Sample a cross-section at V=0 and V=1 (arch profiles)
    print(f'    Arch profile at V=0 (10 points along U):')
    try:
        for uf in [i/10 for i in range(11)]:
            du = domU[0] + uf*(domU[1]-domU[0])
            pt = srf.PointAt(du, domV[0])
            print(f'      U={uf:.1f}: ({pt.X:.3f}, {pt.Y:.3f}, {pt.Z:.3f})')
    except Exception as ex:
        print(f'      ERROR: {ex}')
    
    print(f'    Arch profile at V=1 (10 points along U):')
    try:
        for uf in [i/10 for i in range(11)]:
            du = domU[0] + uf*(domU[1]-domU[0])
            pt = srf.PointAt(du, domV[1])
            print(f'      U={uf:.1f}: ({pt.X:.3f}, {pt.Y:.3f}, {pt.Z:.3f})')
    except Exception as ex:
        print(f'      ERROR: {ex}')
