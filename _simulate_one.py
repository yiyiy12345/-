"""Full simulation on a single design: solar + wind with detailed diagnostics.

Usage: python _simulate_one.py --span 6.5 --cat 11.6
"""
import os, sys, argparse
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

import numpy as np
from collections import defaultdict

from src.utils.config import load_config
from src.geometry.transform import create_building
from src.simulation.solar import build_sky_matrix, evaluate_solar_radiation
from src.simulation.wind import compute_wind_load


def face_areas_and_centers(mesh):
    """Compute area and center for each face of a ladybug Mesh3D."""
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--span', type=float, default=6.5)
    parser.add_argument('--cat', type=float, default=11.6)
    args = parser.parse_args()

    config = load_config(r'C:\Users\Administrator\Desktop\building-opt\config.json')
    
    print(f'=== Full Simulation: span={args.span:.1f}m, cat={args.cat:.1f}m ===')
    print()

    # ---------- 1. GEOMETRY ----------
    mesh = create_building(args.span, args.cat)
    vs = np.array([(v.x, v.y, v.z) for v in mesh.vertices])
    faces_arr = np.array(mesh.faces)
    areas, centers = face_areas_and_centers(mesh)
    
    print(f'--- Geometry ---')
    print(f'  Vertices: {len(vs)}')
    print(f'  Faces:    {len(faces_arr)}')
    print(f'  X: [{vs[:,0].min():.3f}, {vs[:,0].max():.3f}]')
    print(f'  Y: [{vs[:,1].min():.3f}, {vs[:,1].max():.3f}]')
    print(f'  Z: [{vs[:,2].min():.3f}, {vs[:,2].max():.3f}]')
    print(f'  Total area: {areas.sum():.2f} m2')
    print(f'  Face areas: min={areas.min():.4f} max={areas.max():.4f}')
    print()

    # ---------- 2. SOLAR ----------
    print('--- Solar Radiation ---')
    sky = build_sky_matrix(
        config.simulation.epw_file,
        north=config.simulation.north_angle,
    )

    # --- Solar WITHOUT self-occlusion ---
    solar_no_occ = evaluate_solar_radiation(mesh, sky)
    rad_no_occ = np.array(solar_no_occ['radiation_values'])
    rad_density_no_occ = rad_no_occ / areas

    valid_no = rad_density_no_occ > 0
    cv_no_occ = float(np.std(rad_density_no_occ[valid_no]) / np.mean(rad_density_no_occ[valid_no])) if valid_no.sum() > 1 else 0.0

    print(f'  WITHOUT self-occlusion:')
    print(f'    Mean rad density: {np.mean(rad_density_no_occ[valid_no]):.2f} Wh/m2')
    print(f'    CV: {cv_no_occ:.6f}')

    # --- Solar WITH self-occlusion ---
    solar_w_occ = evaluate_solar_radiation(mesh, sky, context_meshes=[mesh])
    rad_w_occ = np.array(solar_w_occ['radiation_values'])
    rad_density_w_occ = rad_w_occ / areas

    valid_wo = rad_density_w_occ > 0
    cv_w_occ = float(np.std(rad_density_w_occ[valid_wo]) / np.mean(rad_density_w_occ[valid_wo])) if valid_wo.sum() > 1 else 0.0

    print(f'  WITH self-occlusion:')
    print(f'    Mean rad density: {np.mean(rad_density_w_occ[valid_wo]):.2f} Wh/m2')
    print(f'    CV: {cv_w_occ:.6f}')
    print()

    # Per-arch breakdown (with occlusion)
    print(f'  Per-arch radiation (with self-occlusion):')
    arches_rad = defaultdict(list)
    for i in range(len(mesh.faces)):
        y_bin = int(round(centers[i,1] / 3.0))
        arches_rad[y_bin].append(rad_density_w_occ[i])

    arch_totals = []
    for arch_key in sorted(arches_rad.keys()):
        vals = np.array(arches_rad[arch_key])
        vv = vals[vals > 0]
        if len(vv) > 0:
            mean_v = np.mean(vv)
            arch_cv = float(np.std(vv) / mean_v) if len(vv) > 1 else 0.0
            arch_totals.append((arch_key, mean_v, arch_cv))
            print(f'    Arch[{arch_key:>2}] Y={arch_key*3:.0f}-{(arch_key+1)*3:.0f}m  '
                  f'mean={mean_v:.1f}  within-CV={arch_cv:.6f}  faces={len(vv)}')

    if arch_totals:
        means = [t[1] for t in arch_totals]
        means_arr = np.array(means)
        print(f'    Arch-to-arch CV: {float(np.std(means_arr)/np.mean(means_arr)):.6f}')
        print(f'    Arch mean range: [{means_arr.min():.1f}, {means_arr.max():.1f}]')
    print()

    # ---------- 3. WIND ----------
    print('--- Wind Load ---')
    import math
    wind_angle_rad = math.radians(config.simulation.wind_direction_degrees)
    wind_dir_vec = (math.cos(wind_angle_rad), math.sin(wind_angle_rad), 0.0)
    total_wind = compute_wind_load(
        meshes=[mesh],
        wind_speed=config.simulation.wind_speed,
        wind_direction=wind_dir_vec,
        cd_value=config.simulation.wind_cd,
    )

    print(f'  Wind speed: {config.simulation.wind_speed} m/s')
    print(f'  Wind angle: {config.simulation.wind_direction_degrees} deg from +X')
    print(f'  Wind dir vector: ({wind_dir_vec[0]:.4f}, {wind_dir_vec[1]:.4f}, 0)')
    print(f'  Drag coeff: {config.simulation.wind_cd}')
    print(f'  TOTAL wind load: {float(total_wind):.1f} N')
    print()

    # ---------- 4. SUMMARY ----------
    print(f'=== SUMMARY ===')
    print(f'  span={args.span}m  cat={args.cat}m')
    print(f'  Solar CV (no occlusion):  {cv_no_occ:.6f}')
    print(f'  Solar CV (with occlusion): {cv_w_occ:.6f}')
    print(f'  Wind load: {total_wind:.1f} N')
    print(f'  Exposed faces: {valid_wo.sum()} / {len(mesh.faces)}')


if __name__ == '__main__':
    main()
