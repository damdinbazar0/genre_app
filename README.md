# Music Genre Predictor

A Streamlit app that loads a pre-trained KNN model (`genre_knn.pkl`) and predicts music genre from audio features.

## Files

- `streamlit_app.py` — Streamlit web app
- `genre_knn.pkl` — saved sklearn model
- `requirements.txt` — app dependencies
- `render.yaml` — optional Render deployment config

## Run locally

```powershell
cd C:\Users\bazar\OneDrive\Desktop\123
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Then open:

- `http://127.0.0.1:8501`

## Deploy on Render

1. Push this repository to GitHub.
2. Create a new Web Service on Render.
3. Connect your GitHub repository.
4. Use this start command:

```bash
streamlit run streamlit_app.py --server.port=$PORT --server.address=0.0.0.0
```

5. Render will install dependencies from `requirements.txt`.

### Optional: `render.yaml`

Render can also use the included `render.yaml` configuration file.

## Notes

- This project is a Streamlit application, not a static site.
- The model file must remain in the repository root with `streamlit_app.py`.
