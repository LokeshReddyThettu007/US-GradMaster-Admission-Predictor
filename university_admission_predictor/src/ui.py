"""
UI components for the University Admission Predictor
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import altair as alt
import pandas as pd
import numpy as np

class UIComponents:
    def __init__(self):
        pass
    
    def create_header(self):
        """Create the application header with animated background"""
        # Header with title and description
        st.markdown("""
        <div style="text-align: center; padding: 1rem; background: linear-gradient(135deg, #0b1226 0%, #1a2a6c 100%); border-radius: 10px; margin-bottom: 2rem;">
            <h1 style="color: white; font-size: 2.5rem; margin-bottom: 0.5rem;">🎓 University Admission Predictor</h1>
            <p style="color: #e0e0ff; font-size: 1.2rem; margin-top: 0;">Predict your chances of admission to US Master's programs and F-1 visa approval</p>
        </div>
        """, unsafe_allow_html=True)
    
    def display_probability_card(self, title, probability, color):
        """
        Display a probability card with progress bar
        
        Args:
            title (str): Card title
            probability (float): Probability value (0-1)
            color (str): Color for the progress bar
        """
        # Convert to percentage for display
        percentage = probability * 100
        
        st.markdown(f"""
        <div style="background-color: #f8f9fa; padding: 1rem; border-radius: 10px; margin-bottom: 1rem; border-left: 5px solid {color};">
            <h3 style="margin-top: 0; color: #333;">{title}</h3>
            <div style="display: flex; align-items: center;">
                <div style="flex-grow: 1; margin-right: 1rem;">
                    <div style="background-color: #e9ecef; border-radius: 5px; height: 20px; overflow: hidden;">
                        <div style="background-color: {color}; width: {percentage}%; height: 100%; border-radius: 5px; transition: width 0.5s ease;"></div>
                    </div>
                </div>
                <div style="font-size: 1.5rem; font-weight: bold; color: {color};">
                    {percentage:.1f}%
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def create_animated_progress(self, label, value, max_value=100):
        """
        Create an animated progress indicator
        
        Args:
            label (str): Progress label
            value (float): Current value
            max_value (float): Maximum value
        """
        percentage = (value / max_value) * 100
        
        st.markdown(f"""
        <div style="margin: 1rem 0;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                <span>{label}</span>
                <span>{value}/{max_value}</span>
            </div>
            <div style="background-color: #e9ecef; border-radius: 10px; height: 10px; overflow: hidden;">
                <div style="background: linear-gradient(90deg, #4CAF50, #8BC34A); width: {percentage}%; height: 100%; border-radius: 10px; transition: width 1s ease;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    def create_feature_importance_chart(self, features, importances, title="Feature Importance"):
        """
        Create a feature importance chart
        
        Args:
            features (list): Feature names
            importances (list): Importance values
            title (str): Chart title
        """
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'feature': features,
            'importance': importances
        }).sort_values('importance', ascending=True)
        
        # Create Plotly chart
        fig = px.bar(
            df,
            x='importance',
            y='feature',
            orientation='h',
            title=title,
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            height=400,
            yaxis={'categoryorder': 'total ascending'},
            margin=dict(l=100, r=20, t=40, b=20)
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_probability_distribution_chart(self, probabilities, title="Probability Distribution"):
        """
        Create a probability distribution chart
        
        Args:
            probabilities (list): Probability values
            title (str): Chart title
        """
        # Create histogram
        fig = go.Figure(data=[go.Histogram(x=probabilities, nbinsx=20)])
        
        fig.update_layout(
            title=title,
            xaxis_title="Probability",
            yaxis_title="Frequency",
            bargap=0.1
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    def create_university_comparison_chart(self, universities, probabilities, title="University Comparison"):
        """
        Create a university comparison chart
        
        Args:
            universities (list): University names
            probabilities (list): Probability values
            title (str): Chart title
        """
        # Create DataFrame
        df = pd.DataFrame({
            'university': universities,
            'probability': probabilities
        }).sort_values('probability', ascending=False)
        
        # Create Altair chart
        chart = alt.Chart(df).mark_bar().encode(
            x=alt.X('probability:Q', title='Admission Probability'),
            y=alt.Y('university:N', title='University', sort='-x'),
            color=alt.Color('probability:Q', scale=alt.Scale(scheme='blues'))
        ).properties(
            title=title,
            height=400
        )
        
        st.altair_chart(chart, use_container_width=True)
    
    def create_animated_background(self):
        """Create an animated background using CSS"""
        st.markdown("""
        <style>
        @keyframes gradientAnimation {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }
        
        .animated-background {
            background: linear-gradient(-45deg, #0b1226, #1a2a6c, #4a235a, #0b1226);
            background-size: 400% 400%;
            animation: gradientAnimation 15s ease infinite;
            height: 100%;
            width: 100%;
            position: fixed;
            top: 0;
            left: 0;
            z-index: -1;
        }
        
        .main-content {
            position: relative;
            z-index: 1;
        }
        </style>
        <div class="animated-background"></div>
        """, unsafe_allow_html=True)
    
    def create_typewriter_effect(self, text, speed=100):
        """
        Create a typewriter effect for text
        
        Args:
            text (str): Text to animate
            speed (int): Typing speed in milliseconds
        """
        st.markdown(f"""
        <style>
        @keyframes typing {{
            from {{ width: 0 }}
            to {{ width: 100% }}
        }}
        
        @keyframes blinkCursor {{
            from {{ border-color: transparent }}
            to {{ border-color: orange }}
        }}
        
        .typewriter {{
            overflow: hidden;
            border-right: .15em solid orange;
            white-space: nowrap;
            margin: 0 auto;
            letter-spacing: .15em;
            animation: 
                typing 3.5s steps(40, end),
                blinkCursor .75s step-end infinite;
        }}
        </style>
        <div class="typewriter">{text}</div>
        """, unsafe_allow_html=True)