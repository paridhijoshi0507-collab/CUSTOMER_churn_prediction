# Customer Churn Prediction

This project predicts whether a telecom customer is likely to churn using a
scikit-learn Random Forest pipeline.

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload these files:
   - `app.py`
   - `train_model.py`
   - `churn_model.joblib`
   - `requirements.txt`
   - `Customer_data.csv`
   - `.streamlit/config.toml`
2. Open [https://share.streamlit.io](https://share.streamlit.io).
3. Sign in with GitHub.
4. Select the repository and set the main file path to `app.py`.
5. Deploy the app.
