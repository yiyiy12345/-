"""Convert basicmodel.3dm to ladybug Mesh3D and run full simulation."""
import os, sys, math
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

import numpy as np
import rhino3dm
from collections import defaultdict

from src.utils.config import load_config
from src.simulation.solar import build_sky_matrix, evaluate_solar_radiation
from src.simulation.wind import compute_wind_load
from ladybug_geometry.geometry3d import Mesh3D, Point3D


def brep_to_ladybug_mesh(brep, density=1.0):
    """Convert Rhino Brep to ladybug Mesh3D by extracting face meshes."""
    all_vertices = []
    all_faces = []
    offset = 0
    
    for fi in range(len(brep.Faces)):
        face = brep.Faces[fi]
        
        # Get the underlying surface
        srf_idx = face.SurfaceIndex if hasattr(face, 'SurfaceIndex') else fi
        if srf_idx >= len(brep.Surfaces):
            continue
        srf = brep.Surfaces[srf_idx]
        
        du = srf.Domain(0)
        dv = srf.Domain(1)
        
        # Parameterize face: divide into grid
        n_u = max(3, int(20 * density))
        n_v = max(3, int(20 * density))
        
        # Build grid vertices on the surface
        grid_pts = []
        for vi in range(n_v + 1):
            vf = vi / n_v
            v = dv.T0 + vf * (dv.T1 - dv.T0)
            row = []
            for ui in range(n_u + 1):
                uf = ui / n_u
                u = du.T0 + uf * (du.T1 - du.T0)
                pt = srf.PointAt(u, v)
                row.append(Point3D(pt.X, pt.Y, pt.Z))
            grid_pts.append(row)
        
        # Add vertices
        for row in grid_pts:
            for pt in row:
                all_vertices.append(pt)
        
        # Add faces (triangulated quads)
        for vi in range(n_v):
            for ui in range(n_u):
                v0 = offset + vi * (n_u + 1) + ui
                v1 = offset + vi * (n_u + 1) + ui + 1
                v2 = offset + (vi + 1) * (n_u + 1) + ui + 1
                v3 = offset + (vi + 1) * (n_u + 1) + ui
                all_faces.append((v0, v1, v2))
                all_faces.append((v0, v2, v3))
        
        offset += (n_v + 1) * (n_u + 1)
    
    return Mesh3D(all_vertices, all_faces)


def face_areas_and_centers(mesh):
    """Compute area and center for each face."""
    areas = []
    centers = []
    for face in mesh.faces:
        vi = [mesh.vertices[idx] for idx in face]
        pts = np.array([(v.x, v.y, v.z) for v in vi])
        if len(vi) == 3:
            a = pts[1] - pts[0]
            b = pts[2] - pts[0]
            area = 0.5 * np.linalg.norm(np.cross(a, b))
        else:
            a1 = pts[1] - pts[0]
            b1 = pts[3] - pts[0]
            a2 = pts[2] - pts[1]
            b2 = pts[3] - pts[1]
            area = 0.5 * (np.linalg.norm(np.cross(a1, b1)) + np.linalg.norm(np.cross(a2, b2)))
        areas.append(area)
        centers.append(pts.mean(axis=0))
    return np.array(areas), np.array(centers)


def main():
    config = load_config(r'C:\Users\Administrator\Desktop\building-opt\config.json')
    
    print('=== Simulation: basicmodel.3dm ===')
    print()
    
    # 1. Load and convert
    model = rhino3dm.File3dm.Read(r'C:\Users\Administrator\Desktop\building-opt\basicmodel.3dm')
    brep = model.Objects[0].Geometry
    bbox = brep.GetBoundingBox()
    print(f'--- File Info ---')
    print(f'  Brep: {len(brep.Faces)} faces, {len(brep.Edges)} edges')
    print(f'  BBox: X=[{bbox.Min.X:.3f},{bbox.Max.X:.3f}]  Y=[{bbox.Min.Y:.3f},{bbox.Max.Y:.3f}]  Z=[{bbox.Min.Z:.3f},{bbox.Max.Z:.3f}]')
    
    mesh = brep_to_ladybug_mesh(brep, density=1.0)
    vs = np.array([(v.x, v.y, v.z) for v in mesh.vertices])
    areas, centers = face_areas_and_centers(mesh)
    
    print()
    print(f'--- Mesh Converted ---')
    print(f'  Vertices: {len(vs)}')
    print(f'  Faces:    {len(mesh.faces)}')
    print(f'  X: [{vs[:,0].min():.3f}, {vs[:,0].max():.3f}]')
    print(f'  Y: [{vs[:,1].min():.3f}, {vs[:,1].max():.3f}]')
    print(f'  Z: [{vs[:,2].min():.3f}, {vs[:,2].max():.3f}]')
    print(f'  Total area: {areas.sum():.2f} m2')
    print()
    
    # Face normals check
    normals = []
    for face in mesh.faces:
        vi = [mesh.vertices[idx] for idx in face]
        v0, v1, v2 = vi[0], vi[1], vi[2]
        a = np.array([v1.x - v0.x, v1.y - v0.y, v1.z - v0.z])
        b = np.array([v2.x - v0.x, v2.y - v0.y, v2.z - v0.z])
        n = np.cross(a, b)
        nn = np.linalg.norm(n)
        normals.append(n / nn if nn > 0 else n)
    normals = np.array(normals)
    print(f'--- Face Normals ---')
    print(f'  Z>0 (upward):  {(normals[:,2] > 0).sum()}')
    print(f'  Z<0 (downward): {(normals[:,2] < 0).sum()}')
    print()
    
    # 2. Solar
    print('--- Solar Radiation ---')
    sky = build_sky_matrix(config.simulation.epw_file, north=config.simulation.north_angle)
    
    solar_result = evaluate_solar_radiation(mesh, sky)
    rad_vals = np.array(solar_result['radiation_values'])
    rad_density = rad_vals / areas
    
    valid = rad_density > 0
    cv = float(np.std(rad_density[valid]) / np.mean(rad_density[valid])) if valid.sum() > 1 else 0.0
    
    print(f'  Mean rad density: {np.mean(rad_density[valid]):.2f} Wh/m2')
    print(f'  Std:              {np.std(rad_density[valid]):.2f} Wh/m2')
    print(f'  CV:               {cv:.6f}')
    print(f'  Exposed faces:    {valid.sum()} / {len(mesh.faces)}')
    
    # Per-Y band (each 3m section)
    print(f'\n  Per-segment radiation:')
    seg_rad = defaultdict(list)
    for i in range(len(mesh.faces)):
        y_bin = int(round(centers[i,1] / 3.0))
        seg_rad[y_bin].append(rad_density[i])
    
    for sk in sorted(seg_rad.keys()):
        vals = np.array(seg_rad[sk])
        vv = vals[vals > 0]
        if len(vv) > 0:
            scv = float(np.std(vv) / np.mean(vv)) if len(vv) > 1 else 0.0
            print(f'    Y≈{sk*3:3.0f}m: mean={np.mean(vv):.1f}  CV={scv:.6f}  faces={len(vv)}')
    print()
    
    # 3. Wind
    print('--- Wind Load ---')
    wind_angle_rad = math.radians(config.simulation.wind_direction_degrees)
    wind_dir = (math.cos(wind_angle_rad), math.sin(wind_angle_rad), 0.0)
    
    total_wind = compute_wind_load(
        meshes=[mesh],
        wind_speed=config.simulation.wind_speed,
        wind_direction=wind_dir,
        cd_value=config.simulation.wind_cd,
    )
    print(f'  Wind speed: {config.simulation.wind_speed} m/s')
    print(f'  Wind angle: {config.simulation.wind_direction_degrees} deg from +X')
    print(f'  TOTAL wind load: {float(total_wind):.1f} N')
    print()
    
    # 4. Summary
    print(f'=== SUMMARY ===')
    print(f'  basicmodel.3dm')
    print(f'  Span: {bbox.Max.X-bbox.Min.X:.1f}m  Width: {bbox.Max.Y-bbox.Min.Y:.1f}m  Height: {bbox.Max.Z:.1f}m')
    print(f'  Solar CV:  {cv:.6f}')
    print(f'  Wind load: {float(total_wind):.1f} N')


if __name__ == '__main__':
    main()
