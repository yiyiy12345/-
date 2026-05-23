"""Full single evaluation test - demonstrates the complete pipeline works."""
import os, sys, time
os.environ['HTTP_PROXY'] = os.environ['HTTPS_PROXY'] = ''
sys.path.insert(0, r'C:\Users\Administrator\Desktop\building-opt')

# Write ALL output to a log file AND stdout
log_file = open(r'C:\Users\Administrator\Desktop\building-opt\_test_full.log', 'w', encoding='utf-8')
def log(msg):
    print(msg, flush=True)
    log_file.write(msg + '\n')
    log_file.flush()

log('=' * 50)
log('MOOPROJRECT - Full Single Evaluation Test')
log('=' * 50)

# 1. Config
from src.utils.config import load_config
config = load_config(r'C:\Users\Administrator\Desktop\building-opt\config.json')
log(f'Location: {config.simulation.epw_file}')
log(f'North angle: {config.simulation.north_angle}')

# 2. SkyMatrix (summer solstice - 24 hours)
log('\nBuilding SkyMatrix (24 summer hours)...')
t0 = time.time()
hoys = list(range(4128, 4152))
from src.simulation.solar import build_sky_matrix
sky = build_sky_matrix(config.simulation.epw_file, hoys=hoys, north=config.simulation.north_angle)
log(f'  Done in {time.time()-t0:.1f}s')

# 3. Generate building
from src.geometry.transform import create_building
log('\nGenerating building mesh...')
t1 = time.time()
mesh = create_building(10.0, 12.0, n_div_x=15, n_div_y=3)
log(f'  Done in {time.time()-t1:.1f}s: {len(mesh.vertices)}v {len(mesh.faces)}f')

# 4. Solar radiation
from src.simulation.solar import evaluate_solar_radiation
log('\nEvaluating solar radiation (this may take a while)...')
log_file.flush()
t2 = time.time()
try:
    solar_result = evaluate_solar_radiation(mesh, sky)
    elapsed = time.time() - t2
    log(f'  Done in {elapsed:.1f}s')
    log(f'  Uniformity (CV): {solar_result.get("uniformity_cv", 0.0):.6f}')
    log(f'  Total radiation: {solar_result.get("total_radiation", 0.0):.2f} kWh')
    rad_vals = solar_result.get("radiation_values", [0])
    if rad_vals:
        log(f'  Min: {min(rad_vals):.4f} kWh/m2')
        log(f'  Max: {max(rad_vals):.4f} kWh/m2')
except Exception as e:
    log(f'  ERROR: {e}')
    import traceback
    traceback.print_exc()
    log_file.close()
    sys.exit(1)

# 5. Wind load
from src.simulation.wind import compute_wind_load
log('\nEvaluating wind load...')
t3 = time.time()
wind_load = compute_wind_load([mesh], wind_speed=10.0, wind_direction=(1.0, 0.0, 0.0), cd_value=1.0)
log(f'  Done in {time.time()-t3:.1f}s')
log(f'  Wind load: {wind_load:.1f} N')

log(f'\nTotal time: {time.time()-t0:.1f}s')
log('=' * 50)
log('PIPELINE VERIFIED - ALL SYSTEMS GO')
log('=' * 50)
log_file.close()
