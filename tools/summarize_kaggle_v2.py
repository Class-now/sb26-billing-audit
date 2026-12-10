"""Same as summarize_kaggle.py but reads results/kaggle-v2/<run> (new simulator, 11-18 data)."""
import runpy, sys
from pathlib import Path

src = (Path(__file__).parent / 'summarize_kaggle.py').read_text(encoding='utf-8')
exec(compile(src.replace("Path('results/kaggle')", "Path('results/kaggle-v2')"), 'summarize_kaggle_v2', 'exec'))
