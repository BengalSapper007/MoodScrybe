import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV

from data_processing import process_all_data

def train_emotion_classifier(X_train, y_train, model_type="logistic_regression"):
    """
    Train emotion classification model
    
    Parameters:
    X_train: Training features
    y_train: Training labels
    model_type (str): Type of model to train
    
    Returns:
    object: Trained model
    """
    if model_type == "naive_bayes":
        model = MultinomialNB()
    elif model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    elif model_type == "svm":
        model = SVC(kernel='linear', probability=True, random_state=42)
    elif model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Train the model
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X, y, dataset_name="Dataset"):
    """
    Evaluate model performance
    
    Parameters:
    model: Trained model
    X: Features
    y: True labels
    dataset_name (str): Name of the dataset for printing
    
    Returns:
    float: Accuracy score
    """
    # Make predictions
    y_pred = model.predict(X)
    
    # Calculate accuracy
    accuracy = accuracy_score(y, y_pred)
    
    # Generate classification report
    report = classification_report(y, y_pred)
    
    # Print results
    print(f"--- {dataset_name} Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    
    return accuracy

def plot_confusion_matrix(model, X, y, class_names=None):
    """
    Plot confusion matrix for model evaluation
    
    Parameters:
    model: Trained model
    X: Features
    y: True labels
    class_names (list): Names of classes
    """
    # Get predictions
    y_pred = model.predict(X)
    
    # Compute confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('models/confusion_matrix.png')
    plt.close()

def optimize_hyperparameters(X_train, y_train, X_val, y_val):
    """
    Perform hyperparameter optimization
    
    Parameters:
    X_train, y_train: Training data
    X_val, y_val: Validation data
    
    Returns:
    str: Best model type
    dict: Best hyperparameters
    """
    best_accuracy = 0
    best_model_type = None
    best_params = None
    
    # Models and parameters to try
    models = {
        "naive_bayes": {
            "model": MultinomialNB(),
            "params": {
                "alpha": [0.1, 0.5, 1.0, 2.0]
            }
        },
        "logistic_regression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                "C": [0.1, 1.0, 10.0],
                "solver": ['liblinear', 'lbfgs']
            }
        },
        "svm": {
            "model": SVC(probability=True, random_state=42),
            "params": {
                "C": [0.1, 1.0, 10.0],
                "kernel": ['linear', 'rbf']
            }
        },
        "random_forest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 10, 20]
            }
        }
    }
    
    for model_type, model_info in models.items():
        print(f"Optimizing {model_type}...")
        
        # Create grid search
        grid_search = GridSearchCV(
            model_info["model"],
            model_info["params"],
            cv=3,
            scoring="accuracy",
            n_jobs=-1
        )
        
        # Fit grid search
        grid_search.fit(X_train, y_train)
        
        # Get best model
        best_model = grid_search.best_estimator_
        
        # Evaluate on validation set
        accuracy = accuracy_score(y_val, best_model.predict(X_val))
        print(f"  Best params: {grid_search.best_params_}")
        print(f"  Validation accuracy: {accuracy:.4f}")
        
        # Update best model if better
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_type = model_type
            best_params = grid_search.best_params_
    
    print(f"\nBest model: {best_model_type}")
    print(f"Best parameters: {best_params}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    
    return best_model_type, best_params

def train_best_model(X_train, y_train, model_type, params):
    """
    Train model with best hyperparameters
    
    Parameters:
    X_train, y_train: Training data
    model_type (str): Type of model
    params (dict): Model parameters
    
    Returns:
    object: Trained model
    """
    if model_type == "naive_bayes":
        model = MultinomialNB(**params)
    elif model_type == "logistic_regression":
        model = LogisticRegression(max_iter=1000, random_state=42, **params)
    elif model_type == "svm":
        model = SVC(probability=True, random_state=42, **params)
    elif model_type == "random_forest":
        model = RandomForestClassifier(random_state=42, **params)
    
    # Train the model
    model.fit(X_train, y_train)
    return model

def save_model(model, vectorizer, file_path="models/emotion_model.pkl"):
    """
    Save model and vectorizer to file
    
    Parameters:
    model: Trained model
    vectorizer: TF-IDF vectorizer
    file_path (str): Path to save the model
    """
    # Create model data dictionary
    model_data = {
        "model": model,
        "vectorizer": vectorizer
    }
    
    # Save to file
    joblib.dump(model_data, file_path)
    print(f"Model saved to {file_path}")

def train_and_save():
    """
    Complete training pipeline: process data, train and evaluate model, save model
    """
    # Process data
    print("Processing data...")
    (X_train_vec, y_train, X_val_vec, y_val, 
     X_test_vec, y_test, vectorizer) = process_all_data()
    
    # Define emotion class names for better visualization
    emotion_classes = {
        0: "Sadness/Negativity",
        1: "Joy/Happiness",
        2: "Nostalgia/Reflection",
        3: "Anger/Irritation",
        4: "Fear/Anxiety"
    }
    
    # Train initial model for comparison
    print("\nTraining initial model...")
    initial_model = train_emotion_classifier(X_train_vec, y_train)
    evaluate_model(initial_model, X_val_vec, y_val, "Validation (Initial Model)")
    
    # Hyperparameter optimization
    print("\nOptimizing hyperparameters...")
    best_model_type, best_params = optimize_hyperparameters(
        X_train_vec, y_train, X_val_vec, y_val
    )
    
    # Train best model
    print("\nTraining best model...")
    best_model = train_best_model(X_train_vec, y_train, best_model_type, best_params)
    
    # Evaluate best model
    print("\nEvaluating best model...")
    evaluate_model(best_model, X_train_vec, y_train, "Training")
    evaluate_model(best_model, X_val_vec, y_val, "Validation")
    final_accuracy = evaluate_model(best_model, X_test_vec, y_test, "Test")
    
    # Plot confusion matrix
    print("\nGenerating confusion matrix...")
    class_names = [emotion_classes[i] for i in sorted(emotion_classes.keys())]
    plot_confusion_matrix(best_model, X_test_vec, y_test, class_names)
    
    # Save model
    print("\nSaving model...")
    save_model(best_model, vectorizer)
    
    print(f"\nFinal test accuracy: {final_accuracy:.4f}")
    print("Model training completed successfully!")

if __name__ == "__main__":
    train_and_save()
