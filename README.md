# 📈 Demand Forecasting of a Retail Store Using Machine Learning

A Machine Learning-based **Retail Demand Forecasting System** that predicts future product sales using historical retail sales data and a Random Forest Regression model.

The project applies data preprocessing, exploratory data analysis, feature engineering, model training, and performance evaluation to identify sales patterns and forecast future product demand.

## 📌 Project Overview

Demand forecasting is an important part of retail business operations. Accurately predicting future product demand helps businesses understand customer purchasing patterns, plan stock requirements, and make better business decisions.

Traditional forecasting methods often rely on simple averages or manual estimations, which may not capture complex patterns in historical sales data.

This project aims to develop a Machine Learning-based demand forecasting model that analyzes historical retail sales information and predicts the expected number of units sold for different products.

The system uses a **Random Forest Regression algorithm** to learn sales patterns from historical data and generate future demand predictions.

## ✨ Features

* 📊 Historical retail sales data analysis
* 🧹 Data cleaning and preprocessing
* 📈 Exploratory Data Analysis (EDA)
* 🧠 Random Forest Regression model
* 🔍 Feature engineering using sales history
* 📅 Date-based feature extraction
* 🔄 Lag feature generation
* 📉 Rolling average feature generation
* 🔮 Future product demand forecasting
* 📊 Interactive Streamlit dashboard
* 📈 Historical sales and future forecast visualization
* 🎯 Model performance evaluation
* 📋 MAE, RMSE, R² Score and MAPE calculation
* 📌 Feature importance analysis

## 🗂️ Dataset

This project uses a retail sales dataset named **retail_sales_data.csv**.

The dataset contains historical sales information from three retail stores covering ten different products over a three-year period.

### Dataset Information

| Description | Details |
|---|---|
| Total Records | 32,850 |
| Total Attributes | 13 |
| Number of Stores | 3 |
| Number of Products | 10 |
| Time Period | January 2021 – December 2023 |
| Target Variable | units_sold |

### Dataset Attributes

* `date` – Date of the sales record
* `store` – Store identifier
* `product` – Product name
* `category` – Product category
* `units_sold` – Number of units sold
* `unit_price` – Price per unit
* `revenue` – Total sales revenue
* `stock_level` – Recorded inventory level
* `lead_time_days` – Supplier lead time in days
* `is_promo` – Promotional indicator
* `is_weekend` – Weekend indicator
* `month` – Month of the sales record
* `weekday` – Day of the week

### Data Preprocessing

The dataset was cleaned and prepared before model training.

The preprocessing steps included:

* Checking and handling missing values.
* Recovering 659 missing `units_sold` values using revenue divided by unit price.
* Verifying revenue consistency.
* Converting sales quantities into integer values.
* Extracting additional date-based features.
* Generating lag features and rolling averages.

After preprocessing, the dataset contained **32,850 records with no missing values**.

## 🧠 Machine Learning Model

A **Random Forest Regression** algorithm is used to forecast product demand.

Random Forest Regression combines multiple decision trees to generate predictions. It is suitable for learning relationships between historical sales patterns and different input features.

### Feature Engineering

The following features were used during model development:

* Store
* Product
* Category
* Unit price
* Promotional indicator
* Weekend indicator
* Month
* Weekday
* Year
* Day
* Quarter
* Sales Lag 1
* Sales Lag 7
* Sales Lag 14
* Sales Lag 28
* Sales Rolling 7
* Sales Rolling 28

Lag features represent previous sales values, while rolling features capture average sales over previous periods.

These features help the model learn historical demand patterns and variations in product sales.

### Model Workflow

```text
Historical Retail Sales Dataset
             |
             ↓
      Data Preprocessing
             |
             ↓
     Exploratory Data Analysis
             |
             ↓
       Feature Engineering
             |
             ↓
   Random Forest Regression
             |
             ↓
       Model Evaluation
             |
             ↓
        Trained Model
             |
             ↓
    Future Demand Forecasting
             |
             ↓
     Streamlit Dashboard
```

## ⚙️ Technologies Used

* **Python** – Main programming language
* **Pandas** – Data manipulation and analysis
* **NumPy** – Numerical computations
* **Scikit-learn** – Machine Learning and Random Forest Regression
* **XGBoost** – Model experimentation
* **Joblib** – Model saving and loading
* **Matplotlib** – Data visualization
* **Seaborn** – Exploratory data visualization
* **Streamlit** – Interactive dashboard
* **Jupyter Notebook** – Data analysis and model development
* **Git and GitHub** – Version control

## 📦 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Sulav-Shrestha652/Demand-Forecasting-of-a-Retail-Store--AIML-Project.git

cd Demand-Forecasting-of-a-Retail-Store--AIML-Project
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

On Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 🚀 How to Run

### 1. Perform Data Analysis

Open Jupyter Notebook:

```bash
jupyter notebook
```

Run the notebook:

```text
notebook/
└── 01_data_analysis.ipynb
```

This notebook contains dataset exploration, preprocessing, visualization, and model development analysis.

### 2. Run the Demand Forecasting Module

The demand forecasting functionality is implemented in:

```text
src/
└── demand_forecasting.py
```

The module loads the trained Random Forest model and performs demand predictions using the required input features.

### 3. Run the Streamlit Dashboard

Start the dashboard:

```bash
streamlit run dashboard.py
```

The dashboard displays historical sales information and future demand forecasts.

## 📊 Model Evaluation

The Random Forest Regression model was evaluated using four performance metrics.

* **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted sales.
* **Root Mean Squared Error (RMSE):** Measures prediction error while giving greater weight to larger errors.
* **R² Score:** Measures how well the model explains variations in the target variable.
* **Mean Absolute Percentage Error (MAPE):** Measures the average absolute prediction error as a percentage.

### Model Performance Results

| Evaluation Metric | Result |
|---|---:|
| MAE | 13.01 |
| RMSE | 19.08 |
| R² Score | 0.9429 |
| MAPE | 10.99% |

The model achieved an R² score of approximately **94.29%**, indicating that it explains a substantial proportion of the variation in product sales within the evaluated data.

The MAPE of **10.99%** represents the average absolute percentage prediction error on the evaluation data.

## 📈 Results and Visualization

The project includes several visualizations to understand retail sales patterns and model performance.

These include:

* Average Daily Sales by Product
* Average Sales by Month
* Monthly Total Sales Trend
* Distribution of Units Sold
* Random Forest Feature Importance
* Historical Sales and Future Demand Forecast

These visualizations help identify product demand patterns, monthly sales variations, and the features contributing to model predictions.

## 📁 Project Structure

```text
Demand-Forecasting-of-a-Retail-Store--AIML-Project/
│
├── dataset/
│   └── retail_sales_data.csv
│
├── models/
│   ├── demand_forecasting_features.pkl
│   ├── demand_forecasting_metrics.json
│   └── demand_forecasting_model.pkl
│
├── notebook/
│   └── 01_data_analysis.ipynb
│
├── src/
│   └── demand_forecasting.py
│
├── dashboard.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Note:** The trained model file `demand_forecasting_model.pkl` is not included in this GitHub repository because its size exceeds GitHub's standard 100 MB file limit. It is required locally to run the trained forecasting model and dashboard.

## 🔮 Future Improvements

Possible future improvements include:

* Experimenting with additional Machine Learning algorithms.
* Exploring advanced time-series forecasting models such as ARIMA and SARIMA.
* Applying hyperparameter tuning to improve model performance.
* Integrating real-time retail sales data.
* Improving forecasting accuracy for individual products.
* Deploying the forecasting system as a web application.
* Developing an API for connecting the forecasting model with other applications.

## 🎯 Applications

Retail demand forecasting can be applied in:

* 🏪 Retail Business Planning
* 📦 Product Demand Prediction
* 📊 Sales Analysis
* 🛒 Stock Planning
* 🚚 Supply Chain Planning
* 📈 Business Decision Support

## 👨‍💻 Author

**Sulav Shrestha**

Information Technology Student

This project was developed as part of academic and practical work in **Artificial Intelligence, Machine Learning, Data Analysis, and Retail Demand Forecasting**.

## 📄 License

This project is intended for educational and academic purposes.
