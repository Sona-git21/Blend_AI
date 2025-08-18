# Blend_AI

# Project Structure
The project is organized into two main files:

test2.py
  Contains the machine learning pipeline.
  Handles data preprocessing, training of individual models, hyperparameter tuning, and the creation of the weighted blending ensemble.
  Saves the final trained ensemble model and other necessary artifacts (like the data scaler) into a .pkl file.
app.py
  The Streamlit web application.
  Loads the pre-trained model from the .pkl file.
  Provides a user interface for entering blend component data and receiving real-time predictions.
  Includes a feature to upload a CSV file for making batch predictions and downloading the results.

## How to Run the Project

### 1. Clone the repository:
```bash
git clone <your_repo_url>

pip install -r requirements.txt
#First, ensure you have the data/train.csv and data/test.csv files in the correct directory.

python test2.py #save the final_ensemble_bundle1.pkl file in the models/ directory

streamlit run app.py
```
