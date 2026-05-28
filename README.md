# Dutch House Rent Predictor

Predict monthly rent prices for rooms, studios, and apartments across the Netherlands using a PyTorch neural network. Data is scraped from Kamernet.

## Features

- Web scraper for Kamernet (20+ Dutch cities)
- Data preprocessing with multi-label filter tag encoding
- PyTorch neural network with early stopping and learning rate scheduling
- Flask web application with a clean UI for interactive predictions
- REST API endpoint for programmatic access

## Project Structure

```
ml-project01/
├── data/
│   ├── raw/                  # Scraped raw listings
│   └── processed/            # Cleaned & encoded train/test data
├── src/
│   ├── scraper/              # Web scraper
│   │   ├── config.py         # Cities & URL configuration
│   │   └── kamernet_scraper.py
│   ├── data/                 # Data processing
│   │   ├── preprocessing.py  # Clean, encode, split
│   │   └── dataset.py        # PyTorch Dataset
│   ├── models/               # Neural network
│   │   ├── neural_net.py     # Model architecture
│   │   ├── train.py          # Training script
│   │   └── predict.py        # Prediction interface
│   └── web/                  # Flask web application
│       ├── app.py
│       ├── templates/
│       └── static/
├── models/                   # Saved model weights
├── notebooks/                # Jupyter notebooks
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

**Note:** The scraper requires Chrome and ChromeDriver for Selenium.

## Usage

### 1. Scrape Data

```bash
python -m src.scraper.kamernet_scraper
```

### 2. Preprocess Data

```bash
python -m src.data.preprocessing
```

### 3. Train Model

```bash
python -m src.models.train
```

### 4. Run Web Application

```bash
python -m src.web.app
```

Open http://localhost:5000 in your browser.

### 5. API Usage

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"city": "Amsterdam", "size_m2": 30, "room_type": "Room", "furnishing": "furnished"}'
```

## Model Architecture

- **Type:** Multi-layer fully connected neural network
- **Layers:** 256 → 128 → 64 → 32 → 1
- **Activation:** ReLU with BatchNorm and Dropout (0.3)
- **Loss:** Mean Squared Error
- **Optimizer:** Adam with ReduceLROnPlateau scheduling
- **Early Stopping:** Patience of 30 epochs

## Features Used

- City, room type, furnishing status
- Size (m²), deposit amount
- Utilities inclusion
- Number of roommates
- Facilities tags (parking, garden, balcony, elevator, etc.)
- Ideal tenant type, gender preference
- Owner type (private, agency, housing corporation)

## License

MIT