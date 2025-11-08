import pandas as pd
import numpy as np
from lifelines import CoxPHFitter, KaplanMeierFitter
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

class SurvivalAnalyzer:
    def __init__(self):
        self.cox_model = CoxPHFitter()
        self.km_fitter = KaplanMeierFitter()
        self.label_encoders = {}
        
    def prepare_data(self, df):
        """Prepare data for survival analysis"""
        df_processed = df.copy()
        
        # Encode categorical variables
        categorical_cols = ['product_category', 'acquisition_channel']
        for col in categorical_cols:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col])
                self.label_encoders[col] = le
        
        return df_processed
    
    def fit_cox_model(self, df):
        """Fit Cox Proportional Hazards model"""
        df_processed = self.prepare_data(df)
        feature_cols = ['age', 'monthly_spend', 'support_tickets', 'product_category', 'acquisition_channel']
        
        cox_data = df_processed[feature_cols + ['duration', 'event']].copy()
        self.cox_model.fit(cox_data, duration_col='duration', event_col='event')
        
        return self.cox_model
    
    def predict_survival(self, df, times=None):
        """Predict survival probabilities"""
        if times is None:
            times = [30, 90, 180, 365]
        
        df_processed = self.prepare_data(df)
        feature_cols = ['age', 'monthly_spend', 'support_tickets', 'product_category', 'acquisition_channel']
        
        survival_probs = self.cox_model.predict_survival_function(df_processed[feature_cols], times=times)
        return survival_probs
    
    def plot_kaplan_meier(self, df, group_col=None):
        """Plot Kaplan-Meier survival curves"""
        plt.figure(figsize=(10, 6))
        
        if group_col:
            groups = df[group_col].unique()
            for group in groups:
                mask = df[group_col] == group
                self.km_fitter.fit(df[mask]['duration'], df[mask]['event'], label=f'{group_col}={group}')
                self.km_fitter.plot()
        else:
            self.km_fitter.fit(df['duration'], df['event'], label='All customers')
            self.km_fitter.plot()
        
        plt.title('Customer Retention Survival Curves')
        plt.xlabel('Days')
        plt.ylabel('Survival Probability')
        plt.legend()
        plt.grid(True, alpha=0.3)
        return plt.gcf()
    
    def get_feature_importance(self):
        """Get feature importance from Cox model"""
        if hasattr(self.cox_model, 'summary'):
            return self.cox_model.summary[['coef', 'exp(coef)', 'p']].sort_values('coef', key=abs, ascending=False)
        return None