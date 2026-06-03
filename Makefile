install:
	python3 -m pip install -r requirements.txt

run:
	python3 -m uvicorn app.api.main:app --reload

app:
	python3 -m uvicorn app.api.main:app --reload

test:
	python3 -m pytest

frontend:
	API_BASE_URL=$${API_BASE_URL:-http://localhost:8000} python3 -m streamlit run frontend/streamlit_app.py --server.headless true --browser.gatherUsageStats false

docker-up:
	docker compose up --build

docker-down:
	docker compose down

format:
	PYTHONPYCACHEPREFIX=.pycache python3 -m compileall app tests frontend

lint:
	PYTHONPYCACHEPREFIX=.pycache python3 -m compileall app tests frontend

seed:
	python3 -m app.database.seed
