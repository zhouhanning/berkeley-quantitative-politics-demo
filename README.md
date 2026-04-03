# Quantitative Politics Interactive Demo

This repository contains an interactive web demo built from a **Berkeley Quantitative Politics** problem set.

## Live demo
Live Streamlit app:
`https://zhouhanning-berkeley-quantitative-politics-demo-app-9u753p.streamlit.app/`

## What the demo includes

The UI recreates the key workflows from your original notebook:

- **Q1 Election Forecasting (US 2024 counties)**: fit Logistic Regression and Random Forest to predict `trumpwon`, with an interactive decision threshold and (optional) permutation importance.
- **Q2 State Capacity (countries)**: build a PCA-based **fragile state index (0–100)** and run K-means clustering (with an interactive world choropleth).

All interactive controls are in English, while the explanation in this README is also in English.

## Datasets

The demo uses the CSV files already included in this repo:

- `pres_2024_results.csv`
- `statecap.csv`

## Local development

1. Create and activate a virtual environment (optional but recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

Then open the shown local URL in your browser.

## Deployment (recommended)

Deploy `app.py` from GitHub to **Streamlit Community Cloud**:

1. Go to Streamlit Community Cloud.
2. Create a new app from this GitHub repo.
3. Set the main file to `app.py`.
4. Ensure `requirements.txt` is at the repository root.

Streamlit Cloud will automatically install dependencies and host the demo.

## About this project

This interactive demo is adapted from a **Berkeley Quantitative Politics** coursework assignment and republishes the key analysis workflows (Q1 election forecasting and Q2 state capacity) as an interactive web experience.

