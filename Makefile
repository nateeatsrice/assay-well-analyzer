.PHONY: setup generate train serve test lint format clean docker-build docker-up docker-down mqtt-sim

# -- Environment ---------------------------------------------------------------
setup:
	uv pip install -r requirements.txt
	uv pip install -e ".[dev]"

# -- Data ----------------------------------------------------------------------
generate:
	python data/generate_plate_images.py --n_plates 50 --output_dir data/raw

# -- Computer Vision Pipeline --------------------------------------------------
process:
	python src/cv/pipeline.py --input_dir data/raw --output_dir data/processed

# -- Model Training ------------------------------------------------------------
train:
	python src/ml/train.py --data_dir data/processed --experiment_name assay_classifier

# -- IoT Simulator -------------------------------------------------------------
mqtt-sim:
	python src/iot/simulator.py --broker localhost --port 1883 --interval 2.0

# -- API Server ----------------------------------------------------------------
serve:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# -- Database ------------------------------------------------------------------
db-init:
	python src/db/init_db.py

# -- Quality -------------------------------------------------------------------
test:
	pytest tests/ -v --cov=src --cov=app --cov-report=term-missing

lint:
	ruff check src/ app/ tests/ data/

format:
	ruff format src/ app/ tests/ data/

# -- Docker --------------------------------------------------------------------
docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down -v

# -- MLflow --------------------------------------------------------------------
mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# -- Cleanup -------------------------------------------------------------------
clean:
	rm -rf data/raw/*.png data/processed/*.csv plots/*.png mlruns/ mlflow.db
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
