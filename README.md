# BMW Price Predictor

A Flask web application and REST API that predicts BMW car prices (in USD) using a Random Forest Regressor trained on a synthetic BMW market dataset.

## Project Structure

```text
bmw_price_predictor/
├── app.py                                      # Flask web app & /predict API
├── train.py                                    # Model training script
├── bmw_price_model.pkl                         # Trained compressed scikit-learn pipeline
├── requirements.txt                            # Python dependencies
├── Procfile                                    # Gunicorn entry point for deployment
├── data/
│   └── bmw_cars_market_dataset_synthetic.csv   # Training dataset (10,000 rows)
└── templates/
    └── index.html                              # Frontend form UI
```

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app locally

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

For production (or platforms using `Procfile`):

```bash
gunicorn app:app
```

### 3. Retrain the model (optional)

```bash
python train.py
```

This trains the preprocessing + `RandomForestRegressor` pipeline on `data/bmw_cars_market_dataset_synthetic.csv` and overwrites `bmw_price_model.pkl`.

## API Usage

**Endpoint:** `POST /predict`  
**Content-Type:** `application/json`

Example request body:

```json
{
  "model": "3 Series",
  "year": 2022,
  "transmission": "automatic",
  "engine_size": 2.0,
  "horsepower": 255,
  "fuel_type": "petrol",
  "drivetrain": "AWD",
  "mileage_km": 25000,
  "fuel_consumption_l_per_100km": 6.8,
  "co2_emissions_g_km": 155,
  "doors": 4,
  "seats": 5,
  "body_type": "sedan",
  "color": "black",
  "owner_count": 1,
  "accident_history": "no",
  "service_history": "full",
  "country_sold": "Germany"
}
```

Example response:

```json
{
  "predicted_price": 48520.15
}
```
