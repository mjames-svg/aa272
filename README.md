# AA 272 | GNSS Velocity Estimation for Football

* NFL player motion at 10 Hz with simulated GPS Doppler at 1 Hz.
* WLS, FDE, robust WLS, strict rejection and Kalman filtering.
* Pixel Watch Doppler, GEDVM driving speeds and SnapperGPS positioning comparisons.
* Stadium obstruction, measurement errors and high speed event detection.
* Python 3.10+ in VS Code. Install dependencies: `python -m pip install -r requirements.txt`.
* See [data/README.md](data/README.md) for required inputs and sources.
* `run_all.py`, `run_phase2.py` and `run_phase3.py`: initial analyses and setup for `run_final_analysis.py`.
* `phase10_geometry_stadium.py`, `phase11_kalman_stadium.py`: stadium and Kalman simulations.
* `phase12_verified_fault_injection.py`, `phase13_gedvm_validation.py`: measured data comparisons.
* `results/`: selected summary tables. Full reproduction requires original datasets, intermediate outputs and manuscript figure assets.
