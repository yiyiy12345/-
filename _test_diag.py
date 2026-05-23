"""Diagnostic test - full solar pipeline with file logging."""
import os, sys
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

LOG = r'C:\Users\Administrator\Desktop\building-opt\_diag.log'
def log(msg):
    with open(LOG, 'a') as f:
        f.write(msg + '\n')
    print(msg, flush=True)

log('=== DIAGNOSTIC TEST START ===')

log('Step 1: imports')
import numpy as np
from ladybug_geometry.geometry3d import Mesh3D, Point3D, Vector3D
from ladybug_radiance.skymatrix import SkyMatrix
from ladybug_radiance.study.radiation import RadiationStudy
from ladybug_radiance.intersection import intersection_matrix, sky_intersection_matrix, binary_to_array
from ladybug.viewsphere import view_sphere
import tempfile, math, subprocess
from ladybug_radiance.config import folders

log('Step 2: create mesh')
from src.geometry.transform import create_building
mesh = create_building(10.0, 12.0, z_offsets=[0.0, 0.0], arch_width=6.0,
                        n_div_x=10, n_div_y=2)
log(f'  Mesh: {len(mesh.vertices)}v {len(mesh.faces)}f')

log('Step 3: build SkyMatrix with 24 hours')
hoys = list(range(310, 334))
sky = SkyMatrix.from_epw(r'C:\Users\Administrator\Desktop\building-opt\weather.epw', hoys=hoys, north=45.0)
sky.compute_sky()
log(f'  Sky data type: {type(sky.data)}, len={len(sky.data)}')
if hasattr(sky.data[1], 'shape'):
    log(f'  Shape of direct: {sky.data[1].shape}')
    log(f'  Shape of diffuse: {sky.data[2].shape}')

log('Step 4: get points and normals')
points = mesh.face_centroids
normals = mesh.face_normals
log(f'  {len(points)} points, {len(normals)} normals')

log('Step 5: prepare vectors')
lb_vecs = view_sphere.tregenza_dome_vectors
north_angle = math.radians(45.0)
lb_vecs = tuple(vec.rotate_xy(north_angle) for vec in lb_vecs)
lb_grnd_vecs = tuple(vec.reverse() for vec in lb_vecs)
vectors = lb_vecs + lb_grnd_vecs
log(f'  {len(vectors)} vectors ({len(lb_vecs)} sky + {len(lb_grnd_vecs)} ground)')

log('Step 6: create sim_folder')
sim_folder = tempfile.mkdtemp(prefix='radiance_diag_')
log(f'  {sim_folder}')

log('Step 7: run intersection_matrix')
try:
    int_mtx = sky_intersection_matrix(
        sky, points, normals, [],
        offset_distance=0.1, numericalize=True,
        sim_folder=sim_folder
    )
    log(f'  intersection_matrix type: {type(int_mtx)}')
    if hasattr(int_mtx, 'shape'):
        log(f'  shape: {int_mtx.shape}')
    else:
        log(f'  len: {len(int_mtx)}, first row len: {len(int_mtx[0])}')
    log('  intersection_matrix COMPLETE')
except Exception as e:
    log(f'  ERROR in intersection_matrix: {e}')
    import traceback
    traceback.print_exc()
    log_file = open(LOG, 'a')
    traceback.print_exc(file=log_file)
    log_file.close()
    sys.exit(1)

log('Step 8: compute radiation values')
try:
    mtx_tuple = sky.data
    log(f'  mtx[1] type: {type(mtx_tuple[1])}, dtype: {getattr(mtx_tuple[1], "dtype", "N/A")}')
    log(f'  mtx[2] type: {type(mtx_tuple[2])}, dtype: {getattr(mtx_tuple[2], "dtype", "N/A")}')
    sky_rad = np.array(mtx_tuple[1]) + np.array(mtx_tuple[2])
    log(f'  sky_rad computed, type: {type(sky_rad)}, dtype: {sky_rad.dtype}')
    grd_val = (sky_rad.sum() / len(sky_rad)) * sky.ground_reflectance
    log(f'  grd_val: {grd_val}')
    ground_rad = np.full(len(sky_rad), grd_val)
    all_rad = np.concatenate([sky_rad, ground_rad])
    log(f'  sky_rad shape: {sky_rad.shape}')
    log(f'  all_rad shape: {all_rad.shape}, dtype: {all_rad.dtype}')
    
    log(f'  int_mtx dtype: {int_mtx.dtype}')
    log(f'  Attempting np.dot...')
    # Try without .tolist() first
    result = np.dot(int_mtx, all_rad)
    log(f'  np.dot result type: {type(result)}, shape: {result.shape}')
    log(f'  Converting to list...')
    radiation_values = result.tolist()
    log(f'  {len(radiation_values)} radiation values')
    log(f'  min: {min(radiation_values):.6f}, max: {max(radiation_values):.6f}')
    log('  radiation values COMPUTED')
except Exception as e:
    log(f'  ERROR computing radiation: {e}')
    import traceback
    traceback.print_exc()
    log_file = open(LOG, 'a')
    traceback.print_exc(file=log_file)
    log_file.close()
    sys.exit(1)

log('=== DIAGNOSTIC COMPLETE ===')
