import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import os

# --- Configuration and Initialization ---
# Set a seed for reproducibility across all libraries
np.random.seed(42)
tf.random.set_seed(42)

# File path for the dataset
file_path = "dataset/22070521075_CA1_EDA.csv"
TARGET_COLUMN = 'cruelty_by_husband_or_his_relatives'

def run_regression_analysis():
    # Load the dataset
    df = pd.read_csv(file_path)

    # --- 1. Data Cleaning and Preprocessing ---

    # 1. Fill NaN in 'kidnapping_for_ransom' with 0.0
    df['kidnapping_for_ransom'] = df['kidnapping_for_ransom'].fillna(0.0)

    # Define all crime columns (from index 7 onwards)
    crime_columns = df.columns[7:].tolist()

    # 2. Drop identifier and highly granular location columns
    columns_to_drop = ['id', 'state_code', 'district_code', 'district_name', 'registration_circles']
    df_cleaned = df.drop(columns=columns_to_drop)

    # 3. Feature Engineering: One-hot encode 'state_name'
    df_processed = pd.get_dummies(df_cleaned, columns=['state_name'], drop_first=True)

    # 4. Define the final feature (X) and target (y) set
    X = df_processed.drop(columns=[TARGET_COLUMN])
    y = df_processed[TARGET_COLUMN]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Scaling
    # Identify numerical columns for scaling: all crime columns + 'year'
    crime_columns_in_X = [col for col in X.columns if col not in ['year'] and not col.startswith('state_name_')]
    scaling_columns = crime_columns_in_X + ['year']

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # Fit and transform the numerical features
    X_train_scaled.loc[:, scaling_columns] = scaler.fit_transform(X_train[scaling_columns])
    X_test_scaled.loc[:, scaling_columns] = scaler.transform(X_test[scaling_columns])

    # --- 2. Enhanced EDA Visualizations Code ---
    if not os.path.exists('images'):
        os.makedirs('images')

    # 1. Yearly Trend of Total Crime
    df['Total_Crime'] = df[crime_columns].sum(axis=1)
    yearly_crime = df.groupby('year')['Total_Crime'].sum().reset_index()

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=yearly_crime, x='year', y='Total_Crime', marker='o')
    plt.title('Trend of Total Crime Against Women and Children Over Years', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Total Crime Incidents (Count)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(yearly_crime['year'].unique())
    plt.savefig('images/regression_yearly_trend.png')
    plt.close()


    # 2. Top 10 States by Total Crime
    state_crime = df.groupby('state_name')['Total_Crime'].sum().sort_values(ascending=False).head(10).reset_index()

    plt.figure(figsize=(12, 7))
    sns.barplot(data=state_crime, x='Total_Crime', y='state_name', palette='viridis')
    plt.title('Top 10 States with Highest Total Crime Incidents', fontsize=14)
    plt.xlabel('Total Crime Incidents (Count)', fontsize=12)
    plt.ylabel('State Name', fontsize=12)
    plt.tight_layout()
    plt.savefig('images/regression_top_10_states.png')
    plt.close()


    # 3. Correlation Matrix Plot
    crime_df = df[crime_columns]
    corr_matrix = crime_df.corr()
    target_corr = corr_matrix[TARGET_COLUMN].sort_values(ascending=False)

    # Select top 10 positively and top 5 negatively correlated features
    top_10_features = target_corr[1:11].index.tolist()
    bottom_5_features = target_corr[~target_corr.index.isin([TARGET_COLUMN])].tail(5).index.tolist()
    relevant_features = [TARGET_COLUMN] + top_10_features + bottom_5_features

    relevant_corr_matrix = crime_df[relevant_features].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(relevant_corr_matrix, annot=True, fmt=".2f", cmap='coolwarm',
                cbar_kws={'label': 'Correlation Coefficient'})
    plt.title(f'Correlation Matrix of Crime Types Most Related to \'{TARGET_COLUMN}\'', fontsize=14)
    plt.tight_layout()
    plt.savefig('images/regression_correlation_matrix.png')
    plt.close()


    # 4. New EDA Plot: Crime Distribution Box Plot for Top 5 Most Frequent Crimes
    top_5_frequent_crimes = df[crime_columns].sum().nlargest(5).index.tolist()
    df_melted = df[top_5_frequent_crimes].melt(var_name='Crime Type', value_name='Incident Count')

    plt.figure(figsize=(14, 8))
    sns.boxplot(x='Incident Count', y='Crime Type', data=df_melted, orient='h', palette='pastel')
    plt.xscale('log') # Use log scale due to high skewness/outliers
    plt.title('Distribution of Incident Counts for Top 5 Crimes (Log Scale)', fontsize=14)
    plt.xlabel('Incident Count (Log Scale)', fontsize=12)
    plt.ylabel('Crime Type', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('images/regression_crime_distribution_boxplot.png')
    plt.close()



    # --- 3. ML Model Training and Evaluation (10 Models) ---

    models = {
        # 4 Existing Models
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),

        # 4 New Scikit-learn Models
        "Lasso Regression": Lasso(alpha=0.1, max_iter=10000),
        "Elastic Net Regression": ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42, max_depth=10),
        "KNeighbors Regressor (KNN)": KNeighborsRegressor(n_neighbors=5)
    }

    results = {}

    # Train Scikit-learn Models
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results[name] = {"MAE": mae, "R2 Score": r2, "model": model, "y_pred": y_pred}

    # Train Deep Neural Network 1 (DNN-1 - Complex)
    nn_model_1 = Sequential([
        Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dense(64, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1) # Output layer for regression
    ])
    nn_model_1.compile(optimizer='adam', loss='mae', metrics=['mae'])
    nn_model_1.fit(X_train_scaled, y_train, epochs=10, batch_size=32, verbose=0, validation_split=0.1)

    nn_loss_1, nn_mae_1 = nn_model_1.evaluate(X_test_scaled, y_test, verbose=0)
    nn_y_pred_1 = nn_model_1.predict(X_test_scaled, verbose=0)
    nn_r2_1 = r2_score(y_test, nn_y_pred_1)
    results["Deep Neural Network (DNN-1)"] = {"MAE": nn_mae_1, "R2 Score": nn_r2_1, "model": nn_model_1, "y_pred": nn_y_pred_1}

    # Train Deep Neural Network 2 (DNN-2 - Simple)
    nn_model_2 = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dense(1) # Output layer for regression
    ])
    nn_model_2.compile(optimizer='adam', loss='mae', metrics=['mae'])
    nn_model_2.fit(X_train_scaled, y_train, epochs=10, batch_size=32, verbose=0, validation_split=0.1)

    nn_loss_2, nn_mae_2 = nn_model_2.evaluate(X_test_scaled, y_test, verbose=0)
    nn_y_pred_2 = nn_model_2.predict(X_test_scaled, verbose=0)
    nn_r2_2 = r2_score(y_test, nn_y_pred_2)
    results["Deep Neural Network (DNN-2)"] = {"MAE": nn_mae_2, "R2 Score": nn_r2_2, "model": nn_model_2, "y_pred": nn_y_pred_2}

    # Print Results Table
    results_df = pd.DataFrame({k: {k2: v2 for k2, v2 in v.items() if k2 in ['MAE', 'R2 Score']} for k, v in results.items()}).T

    # --- 4. Enhanced ML Model Visualizations ---

    # 1. Model Comparison Bar Chart
    results_plot_df = results_df.sort_values(by='R2 Score', ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # MAE Plot (Lower is better)
    results_plot_df['MAE'].plot(kind='barh', ax=axes[0], color='skyblue')
    axes[0].set_title('Model Performance Comparison: Mean Absolute Error (MAE)', fontsize=14)
    axes[0].set_xlabel('MAE (Lower is Better)', fontsize=12)
    axes[0].grid(axis='x', linestyle='--', alpha=0.7)

    # R2 Score Plot (Higher is better)
    results_plot_df['R2 Score'].plot(kind='barh', ax=axes[1], color='lightcoral')
    axes[1].set_title('Model Performance Comparison: R-squared Score', fontsize=14)
    axes[1].set_xlabel('R2 Score (Higher is Better)', fontsize=12)
    axes[1].grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('images/regression_model_comparison.png')
    plt.close()



    # Visualizations for the Best Model (Random Forest Regressor)
    rfr_results = results["Random Forest Regressor"]
    rfr_y_pred = rfr_results["y_pred"]
    rfr_model = rfr_results["model"]
    rfr_residuals = y_test - rfr_y_pred

    # 2. Actual vs. Predicted Scatter Plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, rfr_y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.title('Random Forest: Actual vs. Predicted Scatter Plot', fontsize=14)
    plt.xlabel('Actual Values (Cruelty by Husband)', fontsize=12)
    plt.ylabel('Predicted Values', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('images/regression_actual_vs_predicted.png')
    plt.close()



    # 3. Residuals Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=rfr_y_pred, y=rfr_residuals, alpha=0.6)
    plt.hlines(y=0, xmin=rfr_y_pred.min(), xmax=rfr_y_pred.max(), colors='red', linestyles='--')
    plt.title('Random Forest Regressor: Residuals Plot', fontsize=14)
    plt.xlabel('Predicted Values', fontsize=12)
    plt.ylabel('Residuals (Actual - Predicted)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('images/regression_residuals_plot.png')
    plt.close()



    # 4. Actual vs. Predicted Line Plot (Curve Comparison)
    # Sort the test data based on the actual values for a better visual curve comparison
    sort_idx = y_test.argsort()
    y_test_sorted = y_test.iloc[sort_idx]
    rfr_y_pred_sorted = rfr_y_pred[sort_idx]

    plt.figure(figsize=(14, 7))
    plt.plot(np.arange(len(y_test)), y_test_sorted.values, label='Actual Values (Sorted)', color='blue', alpha=0.7)
    plt.plot(np.arange(len(y_test)), rfr_y_pred_sorted, label='Predicted Values (Sorted)', color='red', linestyle='--', alpha=0.7)
    plt.title('Random Forest: Actual vs. Predicted Curve Comparison (Test Set)', fontsize=14)
    plt.xlabel('Test Set Sample Index (Sorted by Actual Value)', fontsize=12)
    plt.ylabel(TARGET_COLUMN + ' Count', fontsize=12)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig('images/regression_actual_vs_predicted_curve.png')
    plt.close()



    # 5. Feature Importance Plot
    feature_importances = pd.Series(rfr_model.feature_importances_, index=X_test_scaled.columns)
    # Filter out features with 0 importance and take top 15
    top_15_features = feature_importances[feature_importances > 0].nlargest(15)

    plt.figure(figsize=(12, 7))
    sns.barplot(x=top_15_features.values, y=top_15_features.index, palette='magma')
    plt.title('Random Forest Regressor: Top 15 Feature Importances', fontsize=14)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig('images/regression_feature_importance.png')
    plt.close()
    
    return results_df

if __name__ == '__main__':
    results_df = run_regression_analysis()
    print("\n--- Model Evaluation Results (10 Models) ---")
    print(results_df.to_markdown())
