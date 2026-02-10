# Assay Well Analyzer

This project demonstrates a complete **laboratory automation pipeline** for analyzing multi-well assay plate images — inspired by the workflows used in [Meso Scale Diagnostics (MSD)](https://www.mesoscale.com/) electrochemiluminescence plate readers. It includes:

* A **synthetic data generator** that creates realistic 96-well plate images with positive, negative, and empty wells at varying signal intensities.
* An **OpenCV computer vision pipeline** that segments individual wells from plate images and extracts quantitative features (intensity, SNR, circularity).
* A **PyTorch classification model** that predicts well status (positive / negative / empty) from extracted features, with experiments tracked via **MLflow**.
* An **MQTT IoT simulator** that emits instrument telemetry (temperature, humidity, status) and a subscriber that ingests readings into a **TimescaleDB** hypertable.
* A **FastAPI service** that accepts plate image uploads, runs the CV + ML pipeline, and returns well-by-well classification results.
* Infrastructure-as-code with **Terraform** for AWS deployment (RDS, ECR, S3) and a **Docker Compose** stack for local development.

## Project structure

```
assay-well-analyzer/
├── .github/workflows/
│   └── ci.yml                        # lint → test → docker build
├── app/
│   └── main.py                       # FastAPI ingest & inference service
├── data/
│   ├── raw/                          # generated plate images (not committed)
│   ├── processed/                    # extracted well features (not committed)
│   └── generate_plate_images.py      # synthetic plate image generator
├── infrastructure/
│   └── mosquitto.conf                # MQTT broker configuration
├── mlruns/                           # MLflow experiment tracking (local)
├── models/                           # saved PyTorch model weights
├── monitoring/                       # (placeholder for Evidently reports)
├── notebooks/
│   └── eda.ipynb                     # exploratory data analysis
├── orchestration/                    # (placeholder for Prefect flows)
├── plots/                            # EDA and training visualizations
├── src/
│   ├── cv/
│   │   └── pipeline.py               # OpenCV well segmentation & feature extraction
│   ├── db/
│   │   ├── init.sql                  # TimescaleDB schema (plates, wells, sensors)
│   │   └── init_db.py                # Python DB helpers and initialization
│   ├── iot/
│   │   ├── simulator.py              # MQTT telemetry publisher
│   │   └── subscriber.py             # MQTT → database ingestion
│   └── ml/
│       └── train.py                  # PyTorch classifier + MLflow logging
├── terraform/
│   └── main.tf                       # AWS: RDS, ECR, S3
├── tests/
│   ├── test_cv/test_pipeline.py      # CV pipeline unit tests
│   ├── test_iot/test_simulator.py    # IoT simulator tests
│   └── test_ml/test_model.py         # Model architecture tests
├── .gitignore
├── .python-version
├── docker-compose.yml                # API + TimescaleDB + Mosquitto + MLflow
├── Dockerfile
├── Makefile
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Pipeline overview

```
[Plate Image] ──→ [OpenCV: segment wells, extract features]
                        │
                        ▼
                  [PyTorch CNN: classify positive/negative/empty]
                        │
                        ▼
               [PostgreSQL + TimescaleDB: store results]
                        │
[MQTT Sensor Data] ──→ [FastAPI: serve predictions + telemetry]
```

## Getting started

1. **Set up a Python environment.** We recommend [uv](https://github.com/astral-sh/uv) for faster dependency installation.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   uv pip install -r requirements.txt
   ```

2. **Generate the synthetic dataset.** Create 50 plate images with ground-truth labels:

   ```bash
   python data/generate_plate_images.py --n_plates 50 --output_dir data/raw
   ```

3. **Run the CV pipeline.** Segment wells and extract features from every plate image:

   ```bash
   python src/cv/pipeline.py --input_dir data/raw --output_dir data/processed
   ```

4. **Explore the data.** Open the EDA notebook to visualize intensity distributions, class balance, and feature separability:

   ```bash
   jupyter notebook notebooks/eda.ipynb
   ```

5. **Train the classifier.** Fit the PyTorch model and log the experiment to MLflow:

   ```bash
   python src/ml/train.py --data_dir data/processed --experiment_name assay_classifier
   ```

6. **View the MLflow UI (optional).** Inspect metrics, compare runs, and review artifacts:

   ```bash
   mlflow ui
   ```

   Then visit `http://127.0.0.1:5000` in your browser.

7. **Start the full stack with Docker (optional).** Spins up the FastAPI service, TimescaleDB, Mosquitto MQTT broker, and MLflow:

   ```bash
   docker compose up -d
   ```

   Then test the API:

   ```bash
   curl -X POST "http://localhost:8000/analyze?plate_id=TEST-001" \
        -F "file=@data/raw/PLT-XXXXXXXX.png"
   ```

8. **Run the IoT simulator (optional).** Publish mock instrument telemetry to the MQTT broker:

   ```bash
   python src/iot/simulator.py --broker localhost --port 1883 --interval 2.0
   ```

## Running tests

```bash
pytest tests/ -v --cov=src --cov=app --cov-report=term-missing
```

Or use the Makefile:

```bash
make test
make lint
```

## AWS deployment

The `terraform/` directory provisions:
* **S3** bucket for plate image storage
* **ECR** repository for the Docker image
* **RDS PostgreSQL** instance (TimescaleDB extension can be added post-provision)

```bash
cd terraform
terraform init
terraform plan -var="db_password=YOUR_PASSWORD"
terraform apply -var="db_password=YOUR_PASSWORD"
```

## Technologies

| Category | Tools |
|---|---|
| **Computer Vision** | OpenCV (HoughCircles, contour analysis, feature extraction) |
| **ML / Deep Learning** | PyTorch, scikit-learn, MLflow |
| **IoT** | MQTT (paho-mqtt), Mosquitto broker |
| **API** | FastAPI, Uvicorn |
| **Database** | PostgreSQL, TimescaleDB (hypertables, time_bucket) |
| **Infrastructure** | Docker, Docker Compose, Terraform |
| **CI/CD** | GitHub Actions, Ruff, PyTest |
| **AWS** | S3, ECR, RDS |

## Notes

* The synthetic data generator and all scripts are self-contained — no external accounts, proprietary data, or lab equipment required.
* The project uses only open-source libraries installable from PyPI.
* The CV pipeline is designed to generalize: swap the synthetic plate images for real microscopy or plate reader outputs and the same segmentation + feature extraction workflow applies.
* The `monitoring/` and `orchestration/` directories are placeholders for Evidently drift detection and Prefect workflow orchestration — consistent with the patterns used in my [fraud-detection](https://github.com/nateeatsrice/fraud-detection) project.
