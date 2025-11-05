import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
import os

# Set a seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# --- Configuration ---
file_path = "dataset/22070521075_CA1_EDA.csv"
TARGET_COLUMN = 'cruelty_by_husband_or_his_relatives'

def run_classification_analysis():
    # Load the dataset
    df = pd.read_csv(file_path)

    # --- 1. Data Cleaning and Preprocessing (Similar to Regression) ---

    # Impute missing values
    df['kidnapping_for_ransom'] = df['kidnapping_for_ransom'].fillna(0.0)

    # Drop identifier columns
    columns_to_drop = ['id', 'state_code', 'district_code', 'district_name', 'registration_circles']
    df_cleaned = df.drop(columns=columns_to_drop)

    # One-hot encode 'state_name'
    df_processed = pd.get_dummies(df_cleaned, columns=['state_name'], drop_first=True)

    # Define feature set X
    X = df_processed.drop(columns=[TARGET_COLUMN])

    # --- 2. Target Transformation for Classification ---

    # Define class bins based on the distribution of the target variable.
    # We will use quantiles to ensure classes are relatively balanced.
    # 33rd percentile (Q1) and 66th percentile (Q2)
    q1 = df_processed[TARGET_COLUMN].quantile(0.33)
    q2 = df_processed[TARGET_COLUMN].quantile(0.66)

    bins = [0, q1, q2, df_processed[TARGET_COLUMN].max() + 1]
    labels = ['Low', 'Medium', 'High']

    # Create the categorical target variable (y_class)
    df_processed['Risk_Level'] = pd.cut(df_processed[TARGET_COLUMN], bins=bins, labels=labels, right=False, include_lowest=True)
    y_class = df_processed['Risk_Level']

    # Split data
    X_train, X_test, y_train_class, y_test_class = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)

    # Scaling features
    crime_columns_in_X = [col for col in X.columns if col not in ['year'] and not col.startswith('state_name_')]
    scaling_columns = crime_columns_in_X + ['year']
    scaler = StandardScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled.loc[:, scaling_columns] = scaler.fit_transform(X_train[scaling_columns])
    X_test_scaled.loc[:, scaling_columns] = scaler.transform(X_test[scaling_columns])

    # --- 3. Model Training and Evaluation (Classification) ---

    # Dictionary for Classification Models
    class_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=10, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    }

    class_results = {}
    best_model_name = ""
    best_f1 = -1

    for name, model in class_models.items():
        model.fit(X_train_scaled, y_train_class)
        y_pred = model.predict(X_test_scaled)

        # Calculate metrics
        acc = accuracy_score(y_test_class, y_pred)
        f1 = f1_score(y_test_class, y_pred, average='weighted')
        
        class_results[name] = {"Accuracy": acc, "F1 Score": f1, "Model": model, "y_pred": y_pred}

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    # --- 4. Evaluate Deep Neural Network (Classification) ---
    # Encode target variable for Keras
    y_train_encoded = to_categorical(y_train_class.factorize(labels)[0], num_classes=len(labels))
    y_test_encoded = to_categorical(y_test_class.factorize(labels)[0], num_classes=len(labels))

    nn_classifier = Sequential([
        Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        Dense(32, activation='relu'),
        Dense(len(labels), activation='softmax') # Output layer with softmax for multiclass classification
    ])
    nn_classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    nn_classifier.fit(X_train_scaled, y_train_encoded, epochs=10, batch_size=32, verbose=0, validation_split=0.1)

    nn_y_pred_probs = nn_classifier.predict(X_test_scaled, verbose=0)
    nn_y_pred = np.array(labels)[np.argmax(nn_y_pred_probs, axis=1)]

    # Calculate metrics for NN
    nn_acc = accuracy_score(y_test_class, nn_y_pred)
    nn_f1 = f1_score(y_test_class, nn_y_pred, average='weighted')

    class_results["DNN Classifier"] = {"Accuracy": nn_acc, "F1 Score": nn_f1, "Model": nn_classifier, "y_pred": nn_y_pred}

    if nn_f1 > best_f1:
        best_model_name = "DNN Classifier"


    # Print Results
    results_df = pd.DataFrame({k: {k2: v2 for k2, v2 in v.items() if k2 in ['Accuracy', 'F1 Score']} for k, v in class_results.items()}).T
    results_df = results_df.sort_values(by='F1 Score', ascending=False)

    # --- 5. Visualization: Confusion Matrix for Best Model ---

    best_model_pred = class_results[best_model_name]["y_pred"]

    # Generate Confusion Matrix
    cm = confusion_matrix(y_test_class, best_model_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    plt.figure(figsize=(8, 7))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False, linewidths=.5, linecolor='black')
    plt.title(f'Confusion Matrix for Best Model: {best_model_name}', fontsize=14)
    plt.ylabel('True Class', fontsize=12)
    plt.xlabel('Predicted Class', fontsize=12)
    if not os.path.exists('images'):
        os.makedirs('images')
    plt.savefig('images/classification_confusion_matrix.png')
    plt.close()

    return results_df, classification_report(y_test_class, best_model_pred, output_dict=True)

if __name__ == '__main__':
    results_df, report = run_classification_analysis()
    print("\n--- Classification Model Evaluation Results ---")
    print(results_df.to_markdown())
    print(f"\nClassification Report for Best Model:")
    print(pd.DataFrame(report).transpose().to_markdown())
