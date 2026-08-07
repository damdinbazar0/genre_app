import pickle
import traceback
from pathlib import Path

p = Path(__file__).with_name('genre_knn.pkl')
print('Model path:', p)
try:
    with open(p, 'rb') as f:
        m = pickle.load(f)
    print('Loaded type:', type(m))
    print('Has predict_proba:', hasattr(m, 'predict_proba'))
    print('Classes:', getattr(m, 'classes_', None))
except Exception:
    traceback.print_exc()
