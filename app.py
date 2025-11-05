import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from ml import run_regression_analysis
from Classification import run_classification_analysis
from clustering import run_clustering_analysis

# Set page config
st.set_page_config(page_title="Crime Analysis and ML Results", layout="wide")

# Title
st.title("Analysis of Crime Against Women and Children in India")

# Sidebar for navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Exploratory Data Analysis (EDA)", "Regression Models", "Classification Models", "Clustering"])

# --- EDA Page ---
if page == "Exploratory Data Analysis (EDA)":
    st.header("Exploratory Data Analysis (EDA)")

    st.subheader("Distribution of Rape Cases (Women Above 18)")
    st.image("images/rape_women_above_18_hist.png", caption="Histogram of rape cases for women above 18.")

    st.subheader("Top 10 Districts by Incident Count")
    st.image("images/top10_districts_bar.png", caption="Bar plot of the top 10 districts with the highest incident counts.")

    st.subheader("Incident Type Distribution")
    st.image("images/incident_type_pie.png", caption="Pie chart showing the distribution of different incident types.")

    st.subheader("Incident Counts by State")
    st.image("images/incident_counts_by_state_bar.png", caption="Grouped bar plot of incident counts by state.")
    
    st.subheader("Yearly Trend of Major Incident Types")
    st.image("images/yearly_trend_line.png", caption="Line plot showing the trend of major incident types over the years.")

    st.subheader("Distribution of Rape Incidents by State")
    st.image("images/statewise_rape_boxplot.png", caption="Boxplot of rape incidents by state.")

    st.subheader("Correlation Between Major Incident Types")
    st.image("images/incident_correlation_heatmap.png", caption="Heatmap of the correlation between major incident types.")

    st.subheader("Top 10 Districts by Cruelty by Husband or Relatives")
    st.image("images/top10_cruelty_districts_bar.png", caption="Bar plot of the top 10 districts with the highest cruelty incidents.")

    st.subheader("Pairwise Relationships Between Incident Types")
    st.image("images/incident_types_pairplot.png", caption="Pairplot of the relationships between major incident types.")

# --- Regression Models Page ---
elif page == "Regression Models":
    st.header("Regression Models")
    st.write("Running regression analysis...")
    results_df = run_regression_analysis()
    st.write("Regression analysis complete.")

    st.subheader("Model Performance")
    st.dataframe(results_df)

    st.subheader("Model Comparison")
    st.image("images/regression_model_comparison.png", caption="Comparison of regression models based on MAE and R2 Score.")

    st.subheader("Best Model: Random Forest Regressor")
    st.image("images/regression_actual_vs_predicted.png", caption="Actual vs. Predicted values for the Random Forest Regressor.")
    st.image("images/regression_residuals_plot.png", caption="Residuals plot for the Random Forest Regressor.")
    st.image("images/regression_actual_vs_predicted_curve.png", caption="Actual vs. Predicted curve comparison for the Random Forest Regressor.")
    st.image("images/regression_feature_importance.png", caption="Top 15 feature importances for the Random Forest Regressor.")

# --- Classification Models Page ---
elif page == "Classification Models":
    st.header("Classification Models")
    st.write("Running classification analysis...")
    results_df, report = run_classification_analysis()
    st.write("Classification analysis complete.")

    st.subheader("Model Performance")
    st.dataframe(results_df)

    st.subheader("Classification Report for Best Model")
    st.dataframe(pd.DataFrame(report).transpose())

    st.subheader("Confusion Matrix for Best Model")
    st.image("images/classification_confusion_matrix.png", caption="Confusion matrix for the best performing classification model.")

# --- Clustering Page ---
elif page == "Clustering":
    st.header("Clustering")
    st.write("Running clustering analysis...")
    optimal_k, cluster_profiles, top_features_by_cluster = run_clustering_analysis()
    st.write("Clustering analysis complete.")

    st.subheader("Elbow Method for Optimal K")
    st.image("images/clustering_elbow_method.png", caption=f"The elbow method suggests an optimal K of {optimal_k}.")

    st.subheader("Cluster Profiles")
    st.dataframe(cluster_profiles)

    st.subheader("Top 5 Features by Cluster")
    st.write(top_features_by_cluster)

    st.subheader("Cluster Centers Profile")
    st.image("images/clustering_cluster_profiles.png", caption="Bar plot of the cluster centers for the top 5 distinguishing crimes.")
