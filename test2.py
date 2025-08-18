import pandas as pd
import numpy as np
import os
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_percentage_error, make_scorer
import xgboost as xgb
import lightgbm as lgb
import sys
from sklearn.multioutput import MultiOutputRegressor

# ==============================================================================
# FuelBlendPreprocessor CLASS - No changes needed
# ==============================================================================
class FuelBlendPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        self.target_names = None
        self.train_data = None
        self.test_data = None
        self.X_train = None
        self.y_train = None
        self.X_test = None

    def load_data(self, train_path, test_path):
        """Loads training and test datasets from CSV files."""
        try:
            self.train_data = pd.read_csv(train_path)
            print(f"Training data shape: {self.train_data.shape}")
            self.test_data = pd.read_csv(test_path)
            print(f"Test data shape: {self.test_data.shape}")
        except FileNotFoundError as e:
            print(f"Error: Data file not found. Please check the paths: {e.filename}", file=sys.stderr)
            sys.exit(1)

    def prepare_data(self):
        """Separates features and targets and stores column names."""
        component_cols = [f'Component{i}_fraction' for i in range(1, 6)]
        property_cols = [f'Component{c}_Property{p}' for c in range(1, 6) for p in range(1, 11)]
        target_cols = [f'BlendProperty{i}' for i in range(1, 11)]
        
        self.feature_names = component_cols + property_cols
        self.target_names = target_cols
        
        self.X_train = self.train_data[self.feature_names]
        self.y_train = self.train_data[self.target_names]
        
        self.X_test = self.test_data[self.feature_names]
        
        print(f"Prepared training features (X_train) shape: {self.X_train.shape}")
        print(f"Prepared training targets (y_train) shape: {self.y_train.shape}")
        print(f"Prepared test features (X_test) shape: {self.X_test.shape}")

    def scale_data(self):
        """Scales the data using StandardScaler, fit on the training data."""
        X_train_scaled = self.scaler.fit_transform(self.X_train)
        X_test_scaled = self.scaler.transform(self.X_test)
        
        return (pd.DataFrame(X_train_scaled, columns=self.feature_names), 
                pd.DataFrame(X_test_scaled, columns=self.feature_names),
                self.y_train)

# ==============================================================================
# UPDATED FuelBlendModels CLASS
# This class handles all model training, tuning, and prediction logic.
# It uses the original, more thorough parameters for best accuracy.
# ==============================================================================
class FuelBlendModels:
    def __init__(self):
        self.models = {}
        self.model_scores = {}
        self.blending_weights = {}
        self.y_train_cols = None

    def calc_mape(self, y_true, y_pred):
        """Calculates the Mean Absolute Percentage Error (MAPE)."""
        if isinstance(y_pred, np.ndarray):
            y_pred = pd.DataFrame(y_pred, columns=y_true.columns, index=y_true.index)
        
        mape_scores = []
        for col in y_true.columns:
            true_values = y_true[col]
            pred_values = y_pred[col]
            
            non_zero_mask = true_values != 0
            if non_zero_mask.sum() == 0:
                mape_scores.append(0)
            else:
                mape_scores.append(mean_absolute_percentage_error(true_values[non_zero_mask], pred_values[non_zero_mask]))
        return np.mean(mape_scores)

    def tune_and_train_model(self, model, params, X_train, y_train, model_name):
        """Tunes and trains a single model using RandomizedSearchCV."""
        print(f"\n--- Training and tuning {model_name} ---")
        
        mape_scorer = make_scorer(self.calc_mape, greater_is_better=False)
        
        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=50,  # <-- RESTORED TO ORIGINAL VALUE
            scoring=mape_scorer,
            cv=3,       # <-- RESTORED TO ORIGINAL VALUE
            verbose=1,
            random_state=42,
            n_jobs=-1
        )
        
        random_search.fit(X_train, y_train)
        best_model = random_search.best_estimator_
        
        print(f"Best parameters found for {model_name}: {random_search.best_params_}")
        
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring=mape_scorer, n_jobs=-1)
        avg_mape = -cv_scores.mean()
        
        self.models[model_name] = best_model
        self.model_scores[model_name] = avg_mape
        
        print(f"{model_name} Cross-Validation MAPE: {avg_mape:.4f}")

    def train_all_models(self, X_train, y_train):
        """Trains and tunes all four base models."""
        self.y_train_cols = y_train.columns
        # Neural Network
        mlp_params = {
            'hidden_layer_sizes': [(100, 50), (256, 128, 64), (512, 256, 128)],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate_init': [0.001, 0.01, 0.1]
        }
        self.tune_and_train_model(MLPRegressor(max_iter=1000, random_state=42, early_stopping=True, n_iter_no_change=20),
                                  mlp_params, X_train, y_train, 'neural_network')
        
        # XGBoost (correctly handles multi-output)
        xgb_params = {
            'n_estimators': [100, 200, 500],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 8],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0]
        }
        self.tune_and_train_model(xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
                                  xgb_params, X_train, y_train, 'xgboost_native')
                                  
        # LightGBM (FIXED: using MultiOutputRegressor)
        lgb_params = {
            'estimator__n_estimators': [100, 200, 500],
            'estimator__learning_rate': [0.01, 0.05, 0.1],
            'estimator__num_leaves': [10, 31, 50],
            'estimator__subsample': [0.6, 0.8, 1.0],
            'estimator__colsample_bytree': [0.6, 0.8, 1.0]
        }
        self.tune_and_train_model(MultiOutputRegressor(lgb.LGBMRegressor(random_state=42, n_jobs=-1)),
                                  lgb_params, X_train, y_train, 'lightgbm')
                                  
        # Random Forest (correctly handles multi-output)
        rf_params = {
            'n_estimators': [100, 200, 500],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        self.tune_and_train_model(RandomForestRegressor(random_state=42, n_jobs=-1),
                                  rf_params, X_train, y_train, 'random_forest')

    def create_blending_ensemble(self, X_train, y_train):
        """Creates a blending ensemble based on the top-performing models."""
        print("\n--- Creating Blending Ensemble with Top Models ---")
        
        model_info = self.model_scores.copy()
        
        sorted_models = sorted(model_info.items(), key=lambda item: item[1])
        top_models_to_blend = sorted_models[:3]
        
        print(f"Blending the following models based on lowest MAPE: {[name for name, _ in top_models_to_blend]}")

        total_inverse_mape = sum(1 / info[1] for info in top_models_to_blend)
        
        for model_name, mape_score in top_models_to_blend:
            weight = (1 / mape_score) / total_inverse_mape
            self.blending_weights[model_name] = weight
            print(f"  > Weight for {model_name}: {weight:.4f}")

    def predict_with_ensemble(self, X_data):
        """Generates predictions using the weighted blending ensemble."""
        blended_preds = pd.DataFrame(np.zeros((X_data.shape[0], len(self.y_train_cols))),
                                     columns=self.y_train_cols)
        
        for model_name, weight in self.blending_weights.items():
            model = self.models[model_name]
            preds = model.predict(X_data)
            
            blended_preds += weight * preds
            
        return blended_preds

    def save_models_and_artifacts(self, preprocessor, file_path="models/ensemble_bundle.pkl"):
        """Saves the entire trained model, scaler, and metadata to a file."""
        print("\nSaving models and artifacts...")
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        ensemble_bundle = {
            'scaler': preprocessor.scaler,
            'model_scores': self.model_scores,
            'feature_names': preprocessor.feature_names,
            'target_names': preprocessor.target_names,
            'blending_weights': self.blending_weights,
            'models': self.models
        }
        
        joblib.dump(ensemble_bundle, file_path)
        print(f"All models and artifacts saved to {file_path} successfully.")

# ==============================================================================
# main FUNCTION - No changes needed
# ==============================================================================
def main():
    pre = FuelBlendPreprocessor()
    pre.load_data("data/train.csv", "data/test.csv")
    
    if pre.train_data is None or pre.test_data is None:
        return

    pre.prepare_data()
    X_train_scaled, X_test_scaled, y_train = pre.scale_data()
    
    trainer = FuelBlendModels()
    
    trainer.train_all_models(X_train_scaled, y_train)
    
    trainer.create_blending_ensemble(X_train_scaled, y_train)

    trainer.save_models_and_artifacts(pre, "models/final_ensemble_bundle1.pkl")

    print("\nMaking final predictions on the test dataset...")
    final_predictions = trainer.predict_with_ensemble(X_test_scaled)
    
    submission_df = pd.DataFrame(final_predictions, columns=pre.target_names)
    submission_df.to_csv("submission_predictions.csv", index=False)
    
    print("Final predictions saved to submission_predictions.csv")

if __name__ == "__main__":
    main()