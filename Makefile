.PHONY: install clean api client pokedata test eval

install:
	pip install -r requirements.txt

run-api:
	uvicorn src.backend.api:app --host 0.0.0.0 --port 8000 --reload
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache

run-app:
	streamlit run src/client/app.py

pokedata:
	python scripts/download_pokedata.py

test:
	python -m pytest -q

eval:
	python -m src.backend.pokegraph.evaluate --per-category 6 --store memory --sleep 4
