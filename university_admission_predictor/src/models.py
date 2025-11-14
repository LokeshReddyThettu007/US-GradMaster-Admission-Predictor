"""
Machine learning models for the University Admission Predictor
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import shap
import joblib
import pickle

class AdmissionPredictor:
    def __init__(self):
        self.models = {}
        self.explainers = {}
        self.is_trained = False
    
    def train_models(self, X, y):
        """
        Train models for admission, visa, and scholarship prediction
        
        Args:
            X (pd.DataFrame): Features
            y (pd.DataFrame): Targets (admit_prob, visa_prob, scholarship_chance)
        """
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Train separate models for each target
        targets = ['admit_prob', 'visa_prob', 'scholarship_chance']
        
        for target in targets:
            # Initialize model
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            
            # Train model
            model.fit(X_train, y_train[target])
            
            # Store model
            self.models[target] = model
            
            # Create SHAP explainer
            explainer = shap.TreeExplainer(model)
            self.explainers[target] = explainer
        
        self.is_trained = True
        return X_test, y_test
    
    def predict(self, X):
        """
        Make predictions for admission, visa, and scholarship chances
        
        Args:
            X (pd.DataFrame or dict): Input features
            
        Returns:
            dict: Predictions for each target
        """
        if not self.is_trained:
            # Return mock predictions if model is not trained
            return {
                'admit_prob': np.random.beta(2, 3),
                'visa_prob': np.random.beta(3, 2),
                'scholarship_chance': np.random.beta(1, 4)
            }
        
        predictions = {}
        for target, model in self.models.items():
            predictions[target] = model.predict(X.reshape(1, -1))[0] if isinstance(X, np.ndarray) else model.predict(pd.DataFrame([X]))[0]
        
        return predictions
    
    def explain_prediction(self, X, target):
        """
        Explain a prediction using SHAP values
        
        Args:
            X (pd.DataFrame or dict): Input features
            target (str): Target variable to explain
            
        Returns:
            dict: SHAP values and feature importance
        """
        if not self.is_trained or target not in self.explainers:
            # Return mock explanation if model is not trained
            return {
                'shap_values': np.random.randn(10),
                'feature_names': [f'feature_{i}' for i in range(10)],
                'base_values': 0.5
            }
        
        explainer = self.explainers[target]
        shap_values = explainer.shap_values(X)
        
        return {
            'shap_values': shap_values,
            'feature_names': X.columns if isinstance(X, pd.DataFrame) else [f'feature_{i}' for i in range(len(X))],
            'base_values': explainer.expected_value
        }
    
    def save_model(self, file_path):
        """
        Save the trained models to disk
        
        Args:
            file_path (str): Path to save the models
        """
        with open(file_path, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'explainers': self.explainers,
                'is_trained': self.is_trained
            }, f)
    
    def load_model(self, file_path):
        """
        Load trained models from disk
        
        Args:
            file_path (str): Path to load the models from
        """
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.explainers = data['explainers']
            self.is_trained = data['is_trained']

class UniversityRecommender:
    def __init__(self):
        self.university_data = None
    
    def fit(self, df):
        """
        Fit the recommender with university data
        
        Args:
            df (pd.DataFrame): University data
        """
        self.university_data = df
    
    def recommend_universities(self, applicant_profile, n_recommendations=5):
        """
        Recommend universities based on applicant profile
        
        Args:
            applicant_profile (dict): Applicant's profile
            n_recommendations (int): Number of recommendations
            
        Returns:
            pd.DataFrame: Recommended universities
        """
        if self.university_data is None:
            return pd.DataFrame()
        
        # Simple recommendation based on GPA and TOEFL
        gpa = applicant_profile.get('ug_gpa_4', 3.0)
        toefl = applicant_profile.get('toefl', 90)
        
        # Filter universities that match criteria
        eligible_universities = self.university_data[
            (self.university_data['min_gpa_4'] <= gpa) & 
            (self.university_data['min_toefl'] <= toefl)
        ].copy()
        
        # Score universities based on match
        eligible_universities['match_score'] = (
            (gpa - eligible_universities['min_gpa_4']) * 0.5 +
            (toefl - eligible_universities['min_toefl']) * 0.3 +
            (1 - eligible_universities['acceptance_rate']) * 0.2
        )
        
        # Sort by match score
        recommendations = eligible_universities.sort_values('match_score', ascending=False).head(n_recommendations)
        
        return recommendations[['applied_university', 'tier', 'acceptance_rate', 'min_gpa_4', 'min_toefl', 'match_score']]

# Utility functions
def calculate_probability_score(applicant_profile, university_criteria):
    """
    Calculate a probability score based on applicant profile and university criteria
    
    Args:
        applicant_profile (dict): Applicant's profile
        university_criteria (dict): University admission criteria
        
    Returns:
        float: Probability score between 0 and 1
    """
    score = 0.5  # Base score
    
    # GPA factor
    gpa = applicant_profile.get('ug_gpa_4', 3.0)
    min_gpa = university_criteria.get('min_gpa_4', 2.5)
    score += min(0.3, (gpa - min_gpa) * 0.2)
    
    # TOEFL factor
    toefl = applicant_profile.get('toefl', 90)
    min_toefl = university_criteria.get('min_toefl', 80)
    score += min(0.2, (toefl - min_toefl) * 0.01)
    
    # Research publications factor
    research = applicant_profile.get('research_pubs', 0)
    score += min(0.1, research * 0.02)
    
    # Work experience factor
    experience = applicant_profile.get('work_experience_months', 0)
    score += min(0.1, experience * 0.005)
    
    # Financial proof factor (for visa)
    financial = applicant_profile.get('financial_proof_usd', 30000)
    avg_tuition = university_criteria.get('avg_annual_tuition_usd', 25000)
    score += min(0.1, max(0, (financial - avg_tuition * 1.5) / 50000) * 0.1)
    
    return np.clip(score, 0, 1)