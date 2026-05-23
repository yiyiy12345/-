"""Debug solar evaluation step by step."""
import os, sys, time
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

print('Step 1: import modules')
from ladybug_geometry.geometry3d import Mesh3D, Point3D
from ladybug_radiance.skymatrix import SkyMatrix
from ladybug_radiance.study.radiation import RadiationStudy
import tempfile, shutil

print('Step 2: create a medium mesh (~400 faces)')
import numpy as np
from src.geometry.transform import create_building
mesh = create_building(10.0, 12.0, z_offsets=[0.0, 0.0], arch_width=6.0,
                        n_div_x=10, n_div_y=2)
print(f'  Mesh: {len(mesh.vertices)}v {len(mesh.faces)}f')

print('Step 3: build SkyMatrix with 24 hours')
hoys = list(range(310, 334))  # Jan 13 - a mid-winter day
sky = SkyMatrix.from_epw(
    r'C:\Users\Administrator\Desktop\building-opt\weather.epw',
    hoys=hoys, north=45.0
)
print('  SkyMatrix created')
sky.compute_sky()
print('  SkyMatrix computed')
print(f'  Sky data: {type(sky.data)} len={len(sky.data) if hasattr(sky.data, "__len__") else "?"}')

print('Step 4: create RadiationStudy')
sim_folder = tempfile.mkdtemp(prefix='radiance_test_')
print(f'  Sim folder: {sim_folder}')

study = RadiationStudy(
    sky, mesh, [],
    offset_distance=0.1,
    by_vertex=False,
    sim_folder=sim_folder,
)
print('  RadiationStudy created')

print(f'  sensors: {len(study.sensors) if hasattr(study, "sensors") else "?"}')
print(f'  sensor_count: {study.sensor_count if hasattr(study, "sensor_count") else "?"}')

print('Step 5: compute()')
t0 = time.time()
try:
    study.compute()
    print(f'  compute() completed in {time.time()-t0:.1f}s')
    print(f'  Radiation values: {list(study.radiation_values)[:5]}')
    print(f'  Total radiation: {study.total_radiation()}')
    print('DONE')
except Exception as e:
    print(f'  ERROR: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Cleanup
try: shutil.rmtree(sim_folder)
except: pass
