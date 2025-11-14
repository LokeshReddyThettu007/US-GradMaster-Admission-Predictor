"""
University Admission Predictor - Premium Glassmorphism UI
Predict admission chances and visa approval probability for US master's programs
"""

import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="🎓 University Admission Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Load custom CSS
def load_css():
    try:
        with open('assets/style.css') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except:
        # Fallback if CSS file not found
        pass
    
    # Additional inline styles for Streamlit
    st.markdown("""
    <style>
    .stApp {
        background: #071124 !important;
        background-image: 
            radial-gradient(circle at 20% 50%, rgba(0, 245, 255, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 80% 80%, rgba(176, 38, 255, 0.1) 0%, transparent 50%),
            radial-gradient(circle at 40% 20%, rgba(0, 255, 209, 0.05) 0%, transparent 50%);
        background-size: 400% 400%;
        animation: gradient-shift 20s ease infinite;
    }
    
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    
    /* Streamlit input styling */
    .stSelectbox > div > div {
        background: rgba(15, 23, 42, 0.5) !important;
        border: 1px solid rgba(0, 245, 255, 0.2) !important;
        border-radius: 12px !important;
        color: #ffffff !important;
    }
    
    .stSelectbox > div > div:focus-within {
        border-color: #00f5ff !important;
        box-shadow: 0 0 0 3px rgba(0, 245, 255, 0.1), 0 0 20px rgba(0, 245, 255, 0.2) !important;
    }
    
    .stNumberInput > div > div > input {
        background: rgba(15, 23, 42, 0.5) !important;
        border: 1px solid rgba(0, 245, 255, 0.2) !important;
        border-radius: 12px !important;
        color: #ffffff !important;
    }
    
    .stNumberInput > div > div > input:focus {
        border-color: #00f5ff !important;
        box-shadow: 0 0 0 3px rgba(0, 245, 255, 0.1), 0 0 20px rgba(0, 245, 255, 0.2) !important;
    }
    
    .stSlider > div > div {
        background: linear-gradient(90deg, rgba(0, 245, 255, 0.3), rgba(0, 255, 209, 0.5)) !important;
    }
    
    .stSlider > div > div > div {
        background: linear-gradient(135deg, #00f5ff, #00ffd1) !important;
        box-shadow: 0 0 20px rgba(0, 245, 255, 0.8) !important;
        border: 2px solid rgba(255, 255, 255, 0.3) !important;
    }
    
    .stCheckbox > label {
        color: rgba(255, 255, 255, 0.9) !important;
        font-weight: 600 !important;
    }
    
    /* Hide Streamlit default elements */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header { visibility: hidden; }
    .stDeployButton { display: none; }
    </style>
    """, unsafe_allow_html=True)

load_css()

# Initialize session state
if 'predictions' not in st.session_state:
    st.session_state.predictions = None
if 'what_if_mode' not in st.session_state:
    st.session_state.what_if_mode = False
if 'original_inputs' not in st.session_state:
    st.session_state.original_inputs = {}
if 'what_if_inputs' not in st.session_state:
    st.session_state.what_if_inputs = {}
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = 'prediction'

def load_data(file_path):
    """Load the university admission data from CSV"""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

def get_university_stats(df):
    """Get university statistics from the dataset"""
    university_stats = df.groupby('applied_university').agg({
        'tier': 'first',
        'acceptance_rate': 'mean',
        'min_gpa_4': 'mean',
        'min_toefl': 'mean',
        'avg_annual_tuition_usd': 'mean',
        'public_or_private': 'first'
    }).reset_index()
    return university_stats

def create_header():
    """Create premium header with title"""
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0; margin-bottom: 2rem;">
        <h1 style="
            font-size: 3rem; 
            font-weight: 800; 
            background: linear-gradient(135deg, #00f5ff, #b026ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin: 0;
            text-shadow: 0 0 40px rgba(0, 245, 255, 0.5);
            letter-spacing: -0.02em;
        ">
            🎓 US GradMaster Admission Predictor
        </h1>
        <p style="
            color: rgba(255, 255, 255, 0.7); 
            font-size: 1.1rem; 
            margin-top: 0.5rem;
            font-weight: 400;
        ">
            Predict your chances of admission to US Master's programs and F-1 visa approval
        </p>
    </div>
    <div class="glass-divider"></div>
    """, unsafe_allow_html=True)

def create_circular_donut_chart(percentage, label, colors):
    """Create animated circular donut chart using Plotly"""
    percentage = max(0, min(100, percentage))
    
    # Create donut chart using pie chart
    fig = go.Figure(data=[go.Pie(
        values=[percentage, 100 - percentage],
        hole=0.7,
        marker_colors=[colors[0], 'rgba(255, 255, 255, 0.1)'],
        textinfo='none',
        hoverinfo='skip',
        rotation=90,
        direction='clockwise',
        sort=False
    )])
    
    fig.update_traces(
        textposition='inside',
        textinfo='none',
        hovertemplate=''
    )
    
    fig.update_layout(
        showlegend=False,
        height=250,
        width=250,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        annotations=[
            dict(
                text=f'<b style="font-size:42px; font-weight:800; color:{colors[0]}; text-shadow: 0 0 20px {colors[0]};">{percentage:.1f}%</b><br><span style="font-size:14px; color:rgba(255,255,255,0.8); font-weight:600;">{label}</span>',
                x=0.5,
                y=0.5,
                xref='paper',
                yref='paper',
                showarrow=False,
                font=dict(size=14)
            )
        ]
    )
    
    return fig

def create_prediction_donuts(admit_prob, visa_prob, scholarship_chance):
    """Create all three prediction donut charts"""
    admit_pct = admit_prob * 100
    visa_pct = visa_prob * 100
    scholarship_pct = scholarship_chance * 100
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        fig_admit = create_circular_donut_chart(
            admit_pct, 
            'Admission<br>Probability', 
            ['#ff6b6b', '#ff8e53']
        )
        st.plotly_chart(fig_admit, use_container_width=True, config={'displayModeBar': False})
    
    with col2:
        fig_visa = create_circular_donut_chart(
            visa_pct, 
            'Visa Approval<br>Probability', 
            ['#0099ff', '#00ffd1']
        )
        st.plotly_chart(fig_visa, use_container_width=True, config={'displayModeBar': False})
    
    with col3:
        fig_scholarship = create_circular_donut_chart(
            scholarship_pct, 
            'Scholarship<br>Chance', 
            ['#ff8e53', '#ffd93d']
        )
        st.plotly_chart(fig_scholarship, use_container_width=True, config={'displayModeBar': False})

def create_glass_form_field(label, value, input_type="text", min_val=None, max_val=None, step=None, options=None, key=None):
    """Create a glass card form field with floating label"""
    if input_type == "selectbox" and options:
        options_html = "".join([f'<option value="{opt}">{opt}</option>' for opt in options])
        input_html = f'<select class="form-input" id="{key}">{options_html}</select>'
    elif input_type == "slider":
        input_html = f'<input type="range" class="form-input" min="{min_val}" max="{max_val}" step="{step}" value="{value}" id="{key}">'
    else:
        input_html = f'<input type="text" class="form-input" value="{value}" id="{key}">'
    
    return f"""
    <div class="form-group">
        <label class="floating-label">{label}</label>
        {input_html}
    </div>
    """

def main():
    # Load data
    df = load_data('../us_university_master_admissions_25000.csv')
    university_stats = get_university_stats(df)
    
    # Create header
    create_header()
    
    # Create tabs using custom styling
    tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Batch Analysis", "📚 University Info"])
    
    with tab1:
        prediction_tab(df, university_stats)
    
    with tab2:
        batch_analysis_tab(df)
    
    with tab3:
        university_info_tab(university_stats)

def prediction_tab(df, university_stats):
    # Get unique values
    universities = sorted(df['applied_university'].unique())
    programs = sorted(df['applied_program'].unique())
    countries = sorted(df['applicant_country'].unique())
    funding_options = sorted(df['funding_status'].unique())
    genders = sorted(df['gender'].unique())
        
    # Default values
    default_university = "University of Texas at Austin" if "University of Texas at Austin" in universities else universities[0] if len(universities) > 0 else ""
    default_program = "AI & Machine Learning" if "AI & Machine Learning" in programs else programs[0] if len(programs) > 0 else ""
    
    # Create two columns
    col1, col2 = st.columns([1.2, 1])
    
    with col1:
        # Applicant Profile Section
        st.markdown("""
        <div class="glass-card" style="margin-bottom: 32px;">
            <h2 style="color: #ffffff; font-size: 24px; font-weight: 700; margin-bottom: 24px; display: flex; align-items: center; gap: 12px;">
                👤 Applicant Profile
            </h2>
        """, unsafe_allow_html=True)
        
        # University selection
        selected_university = st.selectbox(
            "University",
            universities,
            index=universities.index(default_university) if default_university in universities else 0,
            key="university"
        )
        
        # Auto-fill university stats
        university_data = university_stats[university_stats['applied_university'] == selected_university].iloc[0] if not university_stats[university_stats['applied_university'] == selected_university].empty else None
        
        # Program selection
        selected_program = st.selectbox(
            "Program",
            programs,
            index=programs.index(default_program) if default_program in programs else 0,
            key="program"
        )
        
        # Academic scores in grid
        col_gpa, col_gre_q, col_gre_v = st.columns(3)
        with col_gpa:
            ug_gpa = st.number_input(
                "GPA (4.0 scale)",
                min_value=0.0,
                max_value=4.0,
                value=float(university_data['min_gpa_4']) if university_data is not None else 2.19,
                step=0.01,
                key="ug_gpa"
            )
        
        with col_gre_q:
            gre_quant = st.number_input(
                "GRE Quantitative",
                min_value=130,
                max_value=170,
                value=150,
                step=1,
                key="gre_quant"
            )
        
        with col_gre_v:
            gre_verbal = st.number_input(
                "GRE Verbal",
                min_value=130,
                max_value=170,
                value=150,
                step=1,
                key="gre_verbal"
            )
        
        # Test scores
        col_toefl, col_research = st.columns(2)
        with col_toefl:
            toefl = st.number_input(
                "TOEFL Score",
                min_value=0,
                max_value=120,
                value=int(university_data['min_toefl']) if university_data is not None else 88,
                step=1,
                key="toefl"
            )
        
        with col_research:
            research_pubs = st.number_input(
                "Research Publications",
                min_value=0,
                max_value=20,
                value=0,
                step=1,
                key="research_pubs"
            )
        
        # Work experience slider
        work_experience = st.slider(
            "Work Experience (months)",
            min_value=0,
            max_value=240,
            value=12,
            key="work_experience"
        )
        
        # Demographics
        col_age, col_gender, col_country = st.columns(3)
        with col_age:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=80,
                value=25,
                step=1,
                key="age"
            )
        
        with col_gender:
            gender = st.selectbox(
                "Gender",
                genders,
                index=0 if "Male" in genders else 0,
                key="gender"
            )
        
        with col_country:
            country = st.selectbox(
                "Country",
                countries,
                index=countries.index("Pakistan") if "Pakistan" in countries else 0,
                key="country"
            )
        
        # Financial information
        col_funding, col_financial = st.columns(2)
        with col_funding:
            funding_status = st.selectbox(
                "Funding Status",
                funding_options,
                index=funding_options.index("partial-scholarship") if "partial-scholarship" in funding_options else 0,
                key="funding_status"
            )
        
        with col_financial:
            financial_proof = st.number_input(
                "Financial Proof (USD)",
                min_value=0,
                value=50000,
                step=1000,
                key="financial_proof"
            )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Store original inputs
        current_inputs = {
            'applied_university': selected_university,
            'applied_program': selected_program,
            'ug_gpa_4': ug_gpa,
            'gre_quant': gre_quant,
            'gre_verbal': gre_verbal,
            'toefl': toefl,
            'research_pubs': research_pubs,
            'work_experience_months': work_experience,
            'age': age,
            'gender': gender,
            'applicant_country': country,
            'funding_status': funding_status,
            'financial_proof_usd': financial_proof
        }
        
        st.session_state.original_inputs = current_inputs.copy()
        
        # Prediction button
        if st.button("🔮 Predict Admission Chances", type="primary", use_container_width=True):
            with st.spinner("Crunching chances..."):
                time.sleep(1)
                
                # Generate predictions (mock - replace with actual model)
                admit_prob = np.clip(0.223 + (ug_gpa - 2.19) * 0.05 + (toefl - 88) * 0.003, 0, 1)
                visa_prob = np.clip(0.632 + (financial_proof / 50000) * 0.05, 0, 1)
                scholarship_chance = np.clip(0.262 + (research_pubs * 0.03) + (ug_gpa - 2.5) * 0.05, 0, 1)
                
                st.session_state.predictions = {
                    'admit_prob': admit_prob,
                    'visa_prob': visa_prob,
                    'scholarship_chance': scholarship_chance,
                    'explanations': [
                        (f"GPA of {ug_gpa:.2f} is below threshold", "red"),
                        (f"TOEFL {toefl} meets requirements", "green"),
                        (f"Funding affects visa approval", "yellow"),
                        (f"{research_pubs} research publications", "orange")
                    ]
                }
    
    with col2:
        if st.session_state.predictions:
            # Prediction Results Panel
            st.markdown("""
            <div class="glass-card">
                <h2 style="color: #ffffff; font-size: 24px; font-weight: 700; margin-bottom: 24px; text-align: center;">
                    🎯 Prediction Results
                </h2>
            """, unsafe_allow_html=True)
            
            # Circular donut charts
            create_prediction_donuts(
                st.session_state.predictions['admit_prob'],
                st.session_state.predictions['visa_prob'],
                st.session_state.predictions['scholarship_chance']
            )
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Key Factors Section
            st.markdown("""
            <div class="glass-card" style="margin-top: 32px;">
                <h3 class="section-header">📊 Key Factors</h3>
            """, unsafe_allow_html=True)
            
            explanations = st.session_state.predictions['explanations']
            icon_map = {"red": "🔴", "green": "🟢", "yellow": "🟡", "orange": "🟠"}
            
            for exp_text, color in explanations:
                icon = icon_map.get(color, "⚪")
                st.markdown(f"""
                <div class="factor-card">
                    <span class="factor-icon">{icon}</span>
                    <span class="factor-text">{exp_text}</span>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Recommendations Section
            st.markdown("""
            <div class="glass-card" style="margin-top: 32px;">
                <h3 class="section-header">💡 Recommendations</h3>
            """, unsafe_allow_html=True)
            
            recommendations = [
                "Improve TOEFL to 100+",
                "Apply to 3–5 universities",
                "Ensure financial documentation is strong"
            ]
            
            for rec in recommendations:
                st.markdown(f"""
                <div class="recommendation-pill">{rec}</div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # What-If Analysis Section
            st.markdown("""
            <div class="glass-card" style="margin-top: 32px;">
                <h3 class="section-header">🔄 What-If Analysis</h3>
            """, unsafe_allow_html=True)
            
            st.session_state.what_if_mode = st.checkbox("Enable What-if Analysis", key="what_if_check")
            
            if st.session_state.what_if_mode:
                col_whatif1, col_whatif2 = st.columns(2)
                
                with col_whatif1:
                    new_gpa = st.slider(
                        "GPA", 
                        0.0, 4.0, 
                        float(st.session_state.original_inputs['ug_gpa_4']), 
                        0.1,
                        key="whatif_gpa"
                    )
                    new_toefl = st.slider(
                        "TOEFL", 
                        0, 120, 
                        st.session_state.original_inputs['toefl'], 
                        1,
                        key="whatif_toefl"
                    )
                
                with col_whatif2:
                    new_research = st.slider(
                        "Research Pubs", 
                        0, 20, 
                        st.session_state.original_inputs['research_pubs'], 
                        1,
                        key="whatif_research"
                    )
                    new_funding = st.slider(
                        "Financial Proof ($1000s)", 
                        0, 200, 
                        st.session_state.original_inputs['financial_proof_usd']//1000, 
                        1,
                        key="whatif_funding"
                    ) * 1000
                
                # Calculate new predictions
                new_admit_prob = np.clip(
                    st.session_state.predictions['admit_prob'] + 
                    (new_gpa - st.session_state.original_inputs['ug_gpa_4']) * 0.1 + 
                    (new_toefl - st.session_state.original_inputs['toefl']) * 0.003, 
                    0, 1
                )
                new_visa_prob = np.clip(
                    st.session_state.predictions['visa_prob'] + 
                    (new_funding - st.session_state.original_inputs['financial_proof_usd']) * 0.00001, 
                    0, 1
                )
                new_scholarship = np.clip(
                    st.session_state.predictions['scholarship_chance'] + 
                    (new_research - st.session_state.original_inputs['research_pubs']) * 0.03, 
                    0, 1
                )
                
                # Show KPI chips
                delta_admit = (new_admit_prob - st.session_state.predictions['admit_prob']) * 100
                delta_visa = (new_visa_prob - st.session_state.predictions['visa_prob']) * 100
                delta_scholarship = (new_scholarship - st.session_state.predictions['scholarship_chance']) * 100
                
                st.markdown(f"""
                <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 12px; margin-top: 24px;">
                    <div class="kpi-chip red">
                        Admission {new_admit_prob:.1%} ({delta_admit:+.1f}%)
                    </div>
                    <div class="kpi-chip teal">
                        Visa {new_visa_prob:.1%} ({delta_visa:+.1f}%)
                    </div>
                    <div class="kpi-chip orange">
                        Scholarship {new_scholarship:.1%} ({delta_scholarship:+.1f}%)
                    </div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Export & Share Section
            st.markdown("""
            <div class="glass-card" style="margin-top: 32px;">
                <h3 class="section-header">📤 Export & Share</h3>
            """, unsafe_allow_html=True)
            
            col_export1, col_export2 = st.columns(2)
            
            with col_export1:
                if st.button("📄 Export as PDF", use_container_width=True):
                    st.success("PDF export would be available in the full version")
                
            with col_export2:
                if st.button("🔗 Share Results", use_container_width=True):
                    st.success("Sharing link would be generated in the full version")
            
            st.markdown("</div>", unsafe_allow_html=True)

def batch_analysis_tab(df):
    st.markdown("""
    <div class="glass-card">
        <h2 style="color: #ffffff; font-size: 24px; font-weight: 700; margin-bottom: 24px;">
            📊 Batch Analysis
        </h2>
        <p style="color: rgba(255, 255, 255, 0.8); margin-bottom: 24px;">
            Upload a CSV file to analyze multiple applicants at once
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.write(f"Uploaded {len(batch_data)} records")
            st.dataframe(batch_data.head())
            
            if st.button("🔮 Run Batch Predictions"):
                with st.spinner("Processing batch predictions..."):
                    time.sleep(2)
                    
                    results = batch_data.copy()
                    results['admit_prob'] = np.random.beta(2, 3, len(batch_data))
                    results['visa_prob'] = np.random.beta(3, 2, len(batch_data))
                    results['scholarship_chance'] = np.random.beta(1, 4, len(batch_data))
                    
                    st.session_state.batch_results = results
                    
                    st.markdown("### 📊 Batch Summary")
                    col_stat1, col_stat2, col_stat3 = st.columns(3)
                    with col_stat1:
                        st.metric("Avg Admission Chance", f"{results['admit_prob'].mean():.1%}")
                    with col_stat2:
                        st.metric("Avg Visa Chance", f"{results['visa_prob'].mean():.1%}")
                    with col_stat3:
                        st.metric("Avg Scholarship Chance", f"{results['scholarship_chance'].mean():.1%}")
                    
                    st.dataframe(results)
                    
                    csv = results.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results (CSV)",
                        data=csv,
                        file_name="admission_predictions.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Error processing file: {e}")

def university_info_tab(university_stats):
    st.markdown("""
    <div class="glass-card">
        <h2 style="color: #ffffff; font-size: 24px; font-weight: 700; margin-bottom: 24px;">
            📚 University Information
        </h2>
    </div>
    """, unsafe_allow_html=True)
    
    search_term = st.text_input("Search Universities", "")
    
    if search_term:
        filtered_universities = university_stats[
            university_stats['applied_university'].str.contains(search_term, case=False, na=False)
        ]
    else:
        filtered_universities = university_stats
    
    st.markdown(f"Showing {len(filtered_universities)} universities")
    
    display_cols = ['applied_university', 'tier', 'acceptance_rate', 'min_gpa_4', 'min_toefl', 'avg_annual_tuition_usd']
    st.dataframe(filtered_universities[display_cols].reset_index(drop=True))

if __name__ == "__main__":
    main()
