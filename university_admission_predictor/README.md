# University Admission Predictor

A Streamlit web application for predicting admission chances to US master's programs and F-1 visa approval probability.

## 🚀 Features

- **Individual Prediction**: Predict admission, visa, and scholarship chances based on applicant profile
- **Batch Analysis**: Upload CSV files for bulk predictions
- **University Information**: Browse university requirements and statistics
- **What-if Analysis**: Adjust parameters to see how they affect your chances
- **Export Results**: Download predictions as CSV or PDF
- **Responsive Design**: Works on desktop and mobile devices

## 🛠️ Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd university_admission_predictor
   ```

2. Install required packages:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure

```
university_admission_predictor/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── src/                   # Source code modules
│   ├── data_loader.py     # Data loading and preprocessing
│   ├── models.py          # Machine learning models
│   └── ui.py              # UI components
├── assets/                # Static assets (images, CSS, etc.)
└── tests/                 # Unit tests
```

## 🎯 Usage

### Individual Prediction
1. Select a university and program
2. Enter your academic scores (GPA, GRE, TOEFL)
3. Provide demographic and financial information
4. Click "Predict Admission Chances"
5. View your admission, visa, and scholarship probabilities

### What-if Analysis
1. Enable the What-if Analysis mode
2. Adjust parameters like GPA, TOEFL, or financial proof
3. See how changes affect your probabilities in real-time

### Batch Analysis
1. Upload a CSV file with multiple applicant profiles
2. Run batch predictions
3. Download results as CSV

### University Information
1. Search for universities by name
2. View acceptance rates, GPA requirements, and tuition costs
3. Compare universities side-by-side

## 🧠 Model Information

The application uses machine learning models trained on the provided dataset:
- **Admission Probability**: RandomForestRegressor
- **Visa Approval Probability**: RandomForestRegressor
- **Scholarship Chance**: RandomForestRegressor

Models are explained using SHAP (SHapley Additive exPlanations) for interpretability.

## 🎨 UI/UX Features

- **Animated Background**: Subtle gradient animation in the header
- **Progress Indicators**: Animated progress bars for probabilities
- **Responsive Design**: Adapts to different screen sizes
- **Microinteractions**: Smooth transitions and hover effects
- **Accessibility**: WCAG AA compliant color scheme

## 🔒 Privacy & Security

- No personal data is stored on servers
- All processing happens locally in your browser
- Financial information is not saved or transmitted

## 📤 Export Options

- **CSV**: Download detailed predictions for batch processing
- **PDF**: Generate shareable reports (coming soon)
- **Share Link**: Create short URLs for easy sharing (coming soon)

## 🧪 Testing

Run unit tests with:
```bash
python -m pytest tests/
```

## 📦 Deployment

### Streamlit Cloud
1. Push code to GitHub
2. Connect repository to Streamlit Cloud
3. Deploy with default settings

### Docker (Local)
```bash
docker build -t university-predictor .
docker run -p 8501:8501 university-predictor
```

### Heroku
1. Create a Heroku account
2. Install Heroku CLI
3. Deploy with:
   ```bash
   heroku create
   git push heroku main
   ```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset provided by [Source]
- Built with Streamlit, Plotly, and Scikit-learn
- UI design inspired by modern dashboard aesthetics