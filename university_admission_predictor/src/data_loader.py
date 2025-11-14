"""
Data loading and preprocessing module for the University Admission Predictor
"""

import pandas as pd
import numpy as np

class DataLoader:
    def __init__(self):
        pass
    
    def load_data(self, file_path):
        """
        Load the university admission data from CSV
        
        Args:
            file_path (str): Path to the CSV file
            
        Returns:
            pd.DataFrame: Loaded data
        """
        try:
            df = pd.read_csv(file_path)
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return pd.DataFrame()
    
    def get_university_stats(self, df):
        """
        Get university statistics from the dataset
        
        Args:
            df (pd.DataFrame): The dataset
            
        Returns:
            pd.DataFrame: University statistics
        """
        # Group by university to get statistics
        university_stats = df.groupby('applied_university').agg({
            'tier': 'first',
            'acceptance_rate': 'mean',
            'min_gpa_4': 'mean',
            'min_toefl': 'mean',
            'avg_annual_tuition_usd': 'mean',
            'public_or_private': 'first'
        }).reset_index()
        
        return university_stats
    
    def preprocess_data(self, df):
        """
        Preprocess the data for model training
        
        Args:
            df (pd.DataFrame): Raw data
            
        Returns:
            tuple: (X, y) where X is features and y is targets
        """
        # Select relevant columns
        feature_columns = [
            'ug_gpa_4', 'gre_quant', 'gre_verbal', 'toefl', 
            'research_pubs', 'work_experience_months', 'age',
            'financial_proof_usd'
        ]
        
        categorical_columns = [
            'applied_university', 'applicant_country', 'gender', 
            'applied_program', 'funding_status', 'public_or_private'
        ]
        
        target_columns = ['admit_prob', 'visa_prob', 'scholarship_chance']
        
        # Extract features and targets
        X_numeric = df[feature_columns]
        X_categorical = df[categorical_columns]
        y = df[target_columns]
        
        # Handle missing values
        X_numeric = X_numeric.fillna(X_numeric.mean())
        
        # Encode categorical variables
        X_encoded = pd.get_dummies(X_categorical, drop_first=True)
        
        # Combine numeric and encoded features
        X = pd.concat([X_numeric, X_encoded], axis=1)
        
        return X, y