"""Test the fixed solar evaluation."""
import os, sys, time
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

LOG = r'C:\Users\Administrator\Desktop\building-opt\_test_fix.log'
def log(msg):
    with open(LOG, 'a') as f:
        f.write(msg + '\n')
    print(msg, flush=True)

log('=== FIXED SOLAR TEST ===')

log('Importing...')
from src.geometry.transform import create_building
from src.simulation.solar import build_sky_matrix, evaluate_solar_radiation
import tempfile

log('Creating mesh...')
mesh = create_building(10.0, 12.0, z_offsets=[0.0, 0.0], arch_width=6.0,
                        n_div_x=10, n_div_y=2)
log(f'Mesh: {len(mesh.vertices)}v {len(mesh.faces)}f')

log('Building SkyMatrix (24 hours)...')
hoys = list(range(310, 334))
sky = build_sky_matrix(
    r'C:\Users\Administrator\Desktop\building-opt\weather.epw',
    hoys=hoys, north=45.0
)

log('Evaluating solar radiation (FIXED)...')
t0 = time.time()
result = evaluate_solar_radiation(mesh, sky)
dt = time.time() - t0
log(f'Done in {dt:.1f}s')
log(f'Radiation values: {len(result["radiation_values"])}')
log(f'  min: {min(result["radiation_values"]):.6f} kWh/m2')
log(f'  max: {max(result["radiation_values"]):.6f} kWh/m2')
log(f'  total: {result["total_radiation"]:.2f} kWh')
log(f'  CV: {result["uniformity_cv"]:.6f}')

log('=== TEST COMPLETE ===')
