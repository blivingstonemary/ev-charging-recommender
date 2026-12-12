# AI-Based EV Charging Station Recommendation System (India)

## Project Overview

The AI-Based EV Charging Station Recommendation System is a Python-based application that recommends suitable electric vehicle (EV) charging stations based on user preferences and vehicle requirements.

The system processes charging station data and ranks suitable stations using distance, charging power, connector compatibility, and other available parameters. It provides recommendations through an interactive Streamlit interface.

## Objectives

- Identify suitable EV charging stations based on vehicle requirements.
- Filter stations using connector compatibility and travel distance.
- Rank available candidates according to user preferences.
- Provide an interactive interface for exploring recommendations.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Project Structure

```text
ev_charging_recommender/
│
├── app.py
├── requirements.txt
├── README.md
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   ├── stations.csv
│   ├── fetch_india_ocm.py
│   └── prepare_india_data.py
│
├── src/
│   ├── data_loader.py
│   └── recommender.py
│
└── tests/
    └── test_recommender.py
```

## Dataset

The project uses EV charging station data for India obtained from Kaggle.

The dataset is processed to prepare the station information used by the recommendation system. The available dataset has greater coverage in Kerala and Odisha, with limited coverage in other regions.

Some attributes, including charging power, connector type, and charging cost, may use assumed default values when the original dataset does not provide them.

## Methodology

1. **Data Loading:** Load and validate charging station data.
2. **Data Preprocessing:** Clean and prepare station information.
3. **Feature Calculation:** Calculate geographical distance and other relevant charging parameters.
4. **Filtering:** Filter stations based on connector compatibility, distance, and vehicle range requirements.
5. **Recommendation:** Use feature scaling and K-Nearest Neighbors (KNN) to retrieve candidate stations.
6. **Ranking:** Rank candidate stations according to user-selected preferences.
7. **Visualization:** Display recommendations through the Streamlit application.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/blivingstonemary/ev-charging-recommender.git
cd ev-charging-recommender/ev_charging_recommender
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

For Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

## Limitations

- Recommendations use straight-line geographical distance rather than actual road distance.
- Some missing dataset attributes are represented using assumed default values.
- The dataset does not provide complete geographical coverage across India.
- Real-time charging station availability is not currently integrated.

## Testing

Run the following commands to execute the recommender tests:

```bash
pip install pytest
python -m pytest -q tests
```

## Future Enhancements

- Integrate real-time charging station availability.
- Expand the dataset to cover more locations across India.
- Incorporate road-distance and route-based recommendations.
- Improve recommendation accuracy using additional charging station attributes.

## Data Source

Kaggle — EV Charging Station Dataset (India).
