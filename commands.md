Backend (Python via uv, all from repo root)
-- uv venv venv --python 3.12
-- uv pip install --python .\venv\Scripts\python.exe -r requirements.txt
-- .\venv\Scripts\python.exe -m uvicorn backend.api:app --port 8000

Frontend (Node via nvm)
-- cd frontend
-- npm install
-- npm run dev

Scoring pipeline (what the judges' robot runs)
-- bash run.sh ./data ./pickle/model.pkl ./output/predictions.csv
