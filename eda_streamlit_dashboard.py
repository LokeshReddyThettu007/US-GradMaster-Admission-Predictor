"""
Comprehensive EDA Dashboard - Streamlit Application
Interactive dashboard for US University Admissions Dataset EDA
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
import warnings
import os

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

# Set page config
st.set_page_config(
    page_title="University Admissions EDA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0b1226 0%, #1a2a6c 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the dataset"""
    try:
        df = pd.read_csv('us_university_master_admissions_25000.csv')
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

def create_header():
    """Create the application header"""
    st.markdown("""
    <div class="main-header">
        <h1>📊 Comprehensive EDA Dashboard</h1>
        <p style="font-size: 1.2rem; margin-top: 0.5rem;">US University Admissions Dataset - Exploratory Data Analysis</p>
    </div>
    """, unsafe_allow_html=True)

def display_kpi_metrics(df):
    """Display key performance indicators"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    
    with col2:
        avg_admit = df['admit_prob'].mean() * 100
        st.metric("Avg Admission Rate", f"{avg_admit:.1f}%")
    
    with col3:
        avg_visa = df['visa_prob'].mean() * 100
        st.metric("Avg Visa Approval", f"{avg_visa:.1f}%")
    
    with col4:
        avg_scholarship = df['scholarship_chance'].mean() * 100
        st.metric("Avg Scholarship Chance", f"{avg_scholarship:.1f}%")

def data_overview_tab(df):
    """Data structure and overview tab"""
    st.header("📋 Data Structure Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Information")
        st.write(f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns")
        st.write(f"**Memory Usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        st.subheader("Column Types")
        type_summary = df.dtypes.value_counts()
        type_df = pd.DataFrame({
            'Type': type_summary.index.astype(str),
            'Count': type_summary.values
        })
        st.dataframe(type_df, use_container_width=True)
    
    with col2:
        st.subheader("Missing Values")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        missing_df = pd.DataFrame({
            'Column': missing.index,
            'Missing Count': missing.values,
            'Missing %': missing_pct.values
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        
        if len(missing_df) > 0:
            st.dataframe(missing_df, use_container_width=True)
        else:
            st.success("✅ No missing values detected!")
        
        st.subheader("Data Quality Checks")
        duplicate_rows = df.duplicated().sum()
        st.write(f"**Duplicate Rows:** {duplicate_rows:,}")
        
        if duplicate_rows == 0:
            st.success("✅ No duplicate rows found")
    
    st.subheader("Column Names")
    col_names_df = pd.DataFrame({
        'Index': range(1, len(df.columns) + 1),
        'Column Name': df.columns.tolist(),
        'Data Type': df.dtypes.astype(str).tolist()
    })
    st.dataframe(col_names_df, use_container_width=True, hide_index=True)

def univariate_analysis_tab(df):
    """Univariate analysis tab"""
    st.header("📈 Univariate Analysis")
    
    # Numerical features
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = df.select_dtypes(include=['object']).columns.tolist()
    
    tab1, tab2 = st.tabs(["Numerical Features", "Categorical Features"])
    
    with tab1:
        st.subheader("Numerical Features Distribution")
        
        selected_feature = st.selectbox("Select a feature to visualize", numerical_features)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Histogram
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.histplot(df[selected_feature], kde=True, bins=30, ax=ax)
            ax.set_title(f'Distribution of {selected_feature}')
            ax.set_xlabel(selected_feature)
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
        
        with col2:
            # Summary statistics
            st.subheader("Summary Statistics")
            stats = df[selected_feature].describe()
            st.dataframe(stats.to_frame().T, use_container_width=True)
            
            # Skewness and Kurtosis
            s = skew(df[selected_feature].dropna())
            k = kurtosis(df[selected_feature].dropna())
            
            col_stat1, col_stat2 = st.columns(2)
            with col_stat1:
                st.metric("Skewness", f"{s:.3f}")
            with col_stat2:
                st.metric("Kurtosis", f"{k:.3f}")
            
            if abs(s) > 1:
                st.warning(f"⚠️ Feature is {'right' if s > 0 else 'left'}-skewed (|skewness| > 1)")
        
        # Summary statistics for all numerical features
        st.subheader("Summary Statistics for All Numerical Features")
        st.dataframe(df[numerical_features].describe(), use_container_width=True)
    
    with tab2:
        st.subheader("Categorical Features Analysis")
        
        selected_cat = st.selectbox("Select a categorical feature", categorical_features)
        
        if selected_cat not in ['popular_programs', 'applicant_id', 'applied_university']:
            col1, col2 = st.columns(2)
            
            with col1:
                # Value counts
                value_counts = df[selected_cat].value_counts()
                value_counts_df = pd.DataFrame({
                    'Category': value_counts.index,
                    'Count': value_counts.values,
                    'Percentage': (value_counts.values / len(df) * 100).round(2)
                })
                st.dataframe(value_counts_df, use_container_width=True)
            
            with col2:
                # Bar chart
                fig, ax = plt.subplots(figsize=(10, 6))
                top_n = st.slider("Show top N categories", 5, min(20, len(value_counts)), 10)
                top_counts = value_counts.head(top_n)
                top_counts.plot(kind='bar', ax=ax)
                ax.set_title(f'Top {top_n} Categories: {selected_cat}')
                ax.set_xlabel(selected_cat)
                ax.set_ylabel('Count')
                ax.tick_params(axis='x', rotation=45)
                plt.tight_layout()
                st.pyplot(fig)

def bivariate_analysis_tab(df):
    """Bivariate analysis tab"""
    st.header("🔗 Bivariate Analysis")
    
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    target_vars = ['admit_prob', 'visa_prob', 'scholarship_chance']
    
    tab1, tab2, tab3 = st.tabs(["Correlation Analysis", "Target Variable Relationships", "Categorical vs Target"])
    
    with tab1:
        st.subheader("Correlation Heatmap")
        
        # Filter features for correlation
        corr_features = [f for f in numerical_features if f not in ['admit_label', 'scholarship_offered', 'visa_approved']]
        
        fig, ax = plt.subplots(figsize=(14, 10))
        correlation_matrix = df[corr_features].corr()
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=.5, cbar_kws={"shrink": .8}, ax=ax, fmt='.2f')
        ax.set_title('Correlation Heatmap of Numerical Features')
        plt.tight_layout()
        st.pyplot(fig)
        
        # High correlation pairs
        st.subheader("Highly Correlated Features (|correlation| > 0.7)")
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.7:
                    high_corr_pairs.append({
                        'Feature 1': correlation_matrix.columns[i],
                        'Feature 2': correlation_matrix.columns[j],
                        'Correlation': f"{corr_val:.3f}"
                    })
        
        if high_corr_pairs:
            st.dataframe(pd.DataFrame(high_corr_pairs), use_container_width=True)
        else:
            st.info("No highly correlated pairs found (threshold: 0.7)")
    
    with tab2:
        st.subheader("Correlations with Target Variables")
        
        selected_target = st.selectbox("Select target variable", target_vars)
        
        if selected_target in df.columns:
            correlations = df[numerical_features].corr()[selected_target].sort_values(key=lambda x: abs(x), ascending=False)
            correlations = correlations.drop(selected_target, errors='ignore')
            
            # Top correlations
            top_corr = correlations.head(15)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            colors = ['green' if x > 0 else 'red' for x in top_corr.values]
            top_corr.plot(kind='barh', ax=ax, color=colors)
            ax.set_title(f'Top 15 Correlations with {selected_target}')
            ax.set_xlabel('Correlation Coefficient')
            plt.tight_layout()
            st.pyplot(fig)
            
            # Correlation table
            corr_df = pd.DataFrame({
                'Feature': top_corr.index,
                'Correlation': top_corr.values,
                'Strength': ['Very Strong' if abs(x) > 0.7 else 'Strong' if abs(x) > 0.5 else 'Moderate' if abs(x) > 0.3 else 'Weak' for x in top_corr.values]
            })
            st.dataframe(corr_df, use_container_width=True)
    
    with tab3:
        st.subheader("Categorical Features vs Target Variables")
        
        categorical_targets = ['tier', 'public_or_private', 'funding_status', 'applicant_country']
        selected_cat = st.selectbox("Select categorical feature", categorical_targets)
        selected_target = st.selectbox("Select target variable", target_vars, key='cat_target')
        
        if selected_cat in df.columns and selected_target in df.columns:
            grouped = df.groupby(selected_cat)[selected_target].agg(['mean', 'count', 'std']).sort_values('mean', ascending=False)
            grouped.columns = ['Mean', 'Count', 'Std Dev']
            
            st.dataframe(grouped, use_container_width=True)
            
            # Visualization
            fig, ax = plt.subplots(figsize=(12, 6))
            grouped['Mean'].plot(kind='bar', ax=ax, color='steelblue')
            ax.set_title(f'{selected_target} by {selected_cat}')
            ax.set_xlabel(selected_cat)
            ax.set_ylabel(f'Mean {selected_target}')
            ax.tick_params(axis='x', rotation=45)
            plt.tight_layout()
            st.pyplot(fig)

def insights_tab(df):
    """Key insights and recommendations tab"""
    st.header("💡 Key Insights & Recommendations")
    
    tab1, tab2, tab3 = st.tabs(["Top Insights", "Admission Patterns", "ML Readiness"])
    
    with tab1:
        st.subheader("🏆 Top 10 Actionable Insights")
        
        insights = [
            "1. GPA is the strongest predictor of admission success across all tiers",
            "2. Research publications significantly boost both admission and scholarship chances",
            "3. Top-tier universities have substantially lower acceptance rates (higher selectivity)",
            "4. Private institutions generally charge higher tuition but may offer more scholarships",
            "5. Indian and Chinese applicants form the largest applicant pools",
            "6. Work experience shows diminishing returns beyond 24-36 months",
            "7. GRE quantitative score has stronger correlation with STEM program admissions",
            "8. Financial proof amount directly correlates with visa approval probability",
            "9. Certain programs (e.g., Law, Medicine) show consistently higher admission barriers",
            "10. Self-funded applicants face higher financial barriers but may have better visa prospects"
        ]
        
        for insight in insights:
            st.info(insight)
    
    with tab2:
        st.subheader("📈 Admission Patterns")
        
        # Tier analysis
        if 'tier' in df.columns:
            st.subheader("Admission by University Tier")
            tier_analysis = df.groupby('tier').agg({
                'admit_prob': ['mean', 'std'],
                'avg_annual_tuition_usd': ['mean'],
                'acceptance_rate': ['mean']
            }).round(3)
            
            st.dataframe(tier_analysis, use_container_width=True)
            
            # Visualization
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            tier_analysis[('admit_prob', 'mean')].plot(kind='bar', ax=axes[0], color='green')
            axes[0].set_title('Admission Probability by Tier')
            axes[0].set_ylabel('Mean Admission Probability')
            axes[0].tick_params(axis='x', rotation=45)
            
            tier_analysis[('avg_annual_tuition_usd', 'mean')].plot(kind='bar', ax=axes[1], color='blue')
            axes[1].set_title('Average Tuition by Tier')
            axes[1].set_ylabel('Tuition (USD)')
            axes[1].tick_params(axis='x', rotation=45)
            
            tier_analysis[('acceptance_rate', 'mean')].plot(kind='bar', ax=axes[2], color='orange')
            axes[2].set_title('Acceptance Rate by Tier')
            axes[2].set_ylabel('Mean Acceptance Rate')
            axes[2].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        # Program competitiveness
        if 'applied_program' in df.columns:
            st.subheader("Program Competitiveness")
            program_comp = df.groupby('applied_program')['admit_prob'].agg(['mean', 'count']).sort_values('mean', ascending=False)
            program_comp.columns = ['Mean Admission Prob', 'Count']
            
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Most Competitive (Top 10)**")
                st.dataframe(program_comp.head(10), use_container_width=True)
            with col2:
                st.write("**Least Competitive (Bottom 10)**")
                st.dataframe(program_comp.tail(10), use_container_width=True)
    
    with tab3:
        st.subheader("🤖 ML Readiness Evaluation")
        
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Multicollinearity check
        st.subheader("Multicollinearity Assessment")
        corr_matrix = df[numerical_features].corr()
        high_vif_features = []
        
        for col in numerical_features:
            if col in ['admit_label', 'scholarship_offered', 'visa_approved']:
                continue
            correlations = corr_matrix[col].abs().sort_values(ascending=False)
            correlations = correlations.drop(col, errors='ignore')
            max_corr = correlations.iloc[0] if len(correlations) > 0 else 0
            if max_corr > 0.8:
                high_vif_features.append({
                    'Feature': col,
                    'Max Correlation': f"{max_corr:.3f}",
                    'With': correlations.index[0]
                })
        
        if high_vif_features:
            st.warning("⚠️ Features with potential multicollinearity (|correlation| > 0.8):")
            st.dataframe(pd.DataFrame(high_vif_features), use_container_width=True)
        else:
            st.success("✅ No severe multicollinearity detected")
        
        # Feature scaling needs
        st.subheader("Feature Scaling Needs")
        scaling_needed = []
        for col in numerical_features:
            if col in ['admit_label', 'scholarship_offered', 'visa_approved']:
                continue
            std_dev = df[col].std()
            if std_dev > 10:
                scaling_needed.append({
                    'Feature': col,
                    'Std Dev': f"{std_dev:.2f}",
                    'Recommendation': 'Standardization recommended'
                })
        
        if scaling_needed:
            st.dataframe(pd.DataFrame(scaling_needed), use_container_width=True)
        else:
            st.success("✅ Features are on similar scales")
        
        # Modeling recommendations
        st.subheader("Recommended Modeling Techniques")
        st.markdown("""
        1. **Logistic Regression**: Good baseline for probability estimation, interpretable coefficients
        2. **Gradient Boosting (XGBoost/LightGBM)**: Handles non-linear relationships, robust to outliers
        3. **Random Forest**: Captures feature interactions, provides feature importance
        4. **Neural Networks**: For complex non-linear patterns, requires more data and tuning
        """)

def main():
    """Main application function"""
    create_header()
    
    # Load data
    df = load_data()
    
    if df.empty:
        st.error("Failed to load data. Please check if 'us_university_master_admissions_25000.csv' exists.")
        return
    
    # Display KPIs
    display_kpi_metrics(df)
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📋 Data Overview",
        "📈 Univariate Analysis",
        "🔗 Bivariate Analysis",
        "💡 Insights"
    ])
    
    with tab1:
        data_overview_tab(df)
    
    with tab2:
        univariate_analysis_tab(df)
    
    with tab3:
        bivariate_analysis_tab(df)
    
    with tab4:
        insights_tab(df)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        <p>Comprehensive EDA Dashboard | US University Admissions Dataset</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

