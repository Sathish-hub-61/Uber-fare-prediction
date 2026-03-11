# Uber Fare Prediction

## Project Overview
This is a complete end-to-end Machine Learning project to predict Uber taxi fares based on trip details. The project includes data cleaning, feature engineering, exploratory data analysis (EDA), model training, evaluation, saving the best model, and a Streamlit web application to serve predictions.

## Dataset
The project uses the **Uber Fares Dataset** by `yasserh` from Kaggle.
Dataset URL: [https://www.kaggle.com/datasets/yasserh/uber-fares-dataset](https://www.kaggle.com/datasets/yasserh/uber-fares-dataset)

The target variable is `fare_amount`.

## Feature Engineering
- Processed datetime: Extracted `hour`, `day`, and `month` from the `pickup_datetime`.
- Designed new features: Implemented the **Haversine Distance Formula** to calculate the physical geographical distance between pickup and dropoff coordinates, saving it as `distance_km`.
- Handled outliers: Removed negative fares, restricted passenger counts (1–6), and filtered unrealistic distances (like 0 km or >100 km).

## Models Used
We split the data appropriately into train/test sets and compared the performance of three regression models:
1. Linear Regression
2. Random Forest Regressor
3. XGBoost Regressor

### Evaluation Metrics
The models were evaluated primarily using two metrics:
- **Root Mean Squared Error (RMSE)**
- **Mean Absolute Error (MAE)**

The model with the lowest RMSE score is automatically selected as the best estimator and saved via `pickle` to the `model` folder.

## How to Run the Project

### Prerequisites
Make sure you have Python installed, then follow these instructions:

**1. Clone/Navigate to the directory**:
```bash
cd uber-fare-prediction
```

**2. Install requirements**:
Run the following to install all necessary Python packages manually using pip:
```bash
pip install -r requirements.txt
```

**3. Run the Data Pipeline (Download, Train & Evaluate)**:
Ensure your terminal's current directory is `uber-fare-prediction`, then execute:
```bash
python src/download_data.py
python src/train.py
```
*Note: If `download_data.py` fails due to external URL changes, please download `uber.csv` from Kaggle directly and place it in the `data/` folder.*

This step will construct the visual graphs in the `visualizations/` folder, display the comparison table between algorithms, and output `uber_fare_model.pkl`.

**4. Start the Streamlit App**:
Finally, launch the user interface:
```bash
streamlit run app.py
```
This will open up a local web server (typically `http://localhost:8501/`) where you can interactively predict Uber fares using the newly trained model!
