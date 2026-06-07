# 🛡️ Customer Retention CRM & Churn Predictor

An end-to-end Machine Learning pipeline and interactive dashboard that predicts customer churn and provides actionable retention strategies.

## 🚀 Overview
This project demonstrates a full-stack data science workflow applied to a real-world business problem: predicting which customers are likely to cancel their subscriptions (churn). By leveraging the IBM Telco Customer Churn dataset, this project processes raw data, trains an advanced predictive model, interprets the AI's decisions, and deploys a user-friendly web application.

## 🛠️ Tech Stack
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn`, `xgboost`, `imbalanced-learn` (SMOTE)
- **Model Interpretability:** `shap`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Web App / UI:** `streamlit`

## 📊 Key Features
1. **Data Preprocessing & Balancing:** Implemented One-Hot Encoding and StandardScaler to prepare the dataset. Handled severe class imbalance using SMOTE (Synthetic Minority Over-sampling Technique).
2. **Predictive Modeling:** Trained and evaluated an XGBoost classification algorithm, achieving an 83.57% accuracy rate on hidden test data.
3. **AI Interpretability:** Utilized SHAP (SHapley Additive exPlanations) to break open the "black box" of the model, mathematically proving that `Tenure` and `Month-to-Month Contracts` are the primary drivers of churn.
4. **Interactive Dashboard:** Deployed a Streamlit CRM interface where Customer Success Managers can input live customer profiles to receive instant churn risk probabilities and retention recommendations.

## 💻 How to Run Locally
1. Clone this repository.
2. Install the required dependencies:
   ```bash
   pip install pandas scikit-learn xgboost imbalanced-learn shap streamlit matplotlib seaborn
   ```
3. Run the data processing and training scripts:
   ```bash
   python eda.py
   python preprocess.py
   python train.py
   ```
4. Launch the interactive Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## 🧠 Business Impact
This project shifts a company from a *reactive* retention model (trying to save customers after they cancel) to a *proactive* model. By predicting churn risk before it happens, businesses can strategically offer customized incentives (like 1-year contract upgrades) to high-risk customers, directly preventing revenue loss.
