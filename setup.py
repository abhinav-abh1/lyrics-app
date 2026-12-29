# Copies the files the app needs from ml/ into backend/core.  Run:  python setup.py
import pathlib, shutil
here = pathlib.Path(__file__).parent
core = here / 'backend' / 'core'
core.mkdir(parents=True, exist_ok=True)
for f in ['model.py', 'sampling_utils.py', 'meta.json', 'runs/long/best.pt']:
    shutil.copy(here / 'ml' / f, core / pathlib.Path(f).name)
    print('copied', f)
