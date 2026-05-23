"""Test single real evaluation with minimal mesh and single hour."""
import os, sys, time
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

from src.geometry.transform import create_building
from src.simulation.solar import build_sky_matrix, evaluate_solar_radiation
from src.simulation.wind import compute_wind_load
from src.utils.config import load_config

config = load_config(r'C:\Users\Administrator\Desktop\building-opt\config.json')

# Use a TINY mesh
t0 = time.time()
mesh = create_building(10.0, 12.0, z_offsets=[0.0, 0.0], arch_width=6.0,
                        n_div_x=4, n_div_y=1)
print(f'Mesh: {len(mesh.vertices)}v {len(mesh.faces)}f')

# SkyMatrix with JUST 1 hour
hoys = [0]  # Just hour 0 (midnight Jan 1)
sky = build_sky_matrix(config.simulation.epw_file, hoys=hoys, north=config.simulation.north_angle)
print(f'SkyMatrix built in {time.time()-t0:.1f}s')

# Solar radiation on tiny mesh
t2 = time.time()
try:
    solar_result = evaluate_solar_radiation(mesh, sky)
    elapsed = time.time() - t2
    print(f'Solar eval in {elapsed:.1f}s')
    print(f'  CV={solar_result.get("uniformity_cv")}')
except Exception as e:
    print(f'Solar error: {e}')
    import traceback
    traceback.print_exc()

# Wind
wind_load = compute_wind_load(
    [mesh], wind_speed=10.0, wind_direction=(1.0, 0.0, 0.0), cd_value=1.0
)
print(f'Wind: {wind_load:.1f} N')
print(f'Total: {time.time()-t0:.1f}s')
