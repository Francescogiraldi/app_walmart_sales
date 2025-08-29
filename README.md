# 🛒 Walmart Sales Prediction System

A comprehensive Machine Learning application for predicting Walmart store sales using advanced algorithms and interactive visualizations.

## 🚀 Features

### 📊 Data Analysis & Processing
- **Intelligent Data Cleaning**: Handles missing values, outliers, and data inconsistencies
- **Advanced Feature Engineering**: Creates lag features, moving averages, cyclical encoding, and seasonal patterns
- **Comprehensive EDA**: Interactive visualizations for data exploration

### 🤖 Machine Learning Models
- **Multiple Algorithm Support**: Random Forest, Gradient Boosting, Ridge Regression, Linear Regression
- **Hyperparameter Optimization**: Automated grid search for best performance
- **Cross-Validation**: Robust model evaluation to prevent overfitting/underfitting
- **Feature Importance Analysis**: Understand which factors drive sales predictions

### 🔮 Prediction Capabilities
- **Single Week Predictions**: Predict sales for specific weeks
- **Monthly Forecasting**: 4-week rolling predictions
- **Quarterly Analysis**: 12-week trend forecasting
- **Historical Comparison**: Compare predictions with historical data using interactive histograms

### 📈 Advanced Visualizations
- **Interactive Histograms**: Compare predictions vs historical sales distribution
- **Time Series Analysis**: Sales trends over time
- **Store Performance**: Box plots and distribution analysis
- **Feature Importance**: Visual representation of model coefficients

## 🛠️ Installation

1. **Clone or download the project files**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the application**:
   ```bash
   streamlit run walmart_sales_predictor.py
   ```

## 📋 Requirements

- Python 3.8+
- Streamlit >= 1.28.0
- Pandas >= 1.5.0
- NumPy >= 1.24.0
- Scikit-learn >= 1.3.0
- Plotly >= 5.15.0
- Matplotlib >= 3.6.0
- Seaborn >= 0.12.0

## 📁 File Structure

```
WALMART_SALES_PREDICTOR/
├── walmart_sales_predictor.py    # Main application
├── requirements.txt              # Dependencies
├── Walmart_Store_sales.csv      # Dataset
├── README.md                     # Documentation
└── walmart_sales_model.pkl       # Trained model (generated)
```

## 🎯 How to Use

### 1. Data Analysis & Model Training
1. Navigate to "Data Analysis & Model Training" page
2. Upload your `Walmart_Store_sales.csv` file
3. Review data statistics and visualizations
4. Click "🚀 Train Machine Learning Model"
5. Wait for model training and optimization to complete

### 2. Sales Prediction
1. Go to "Sales Prediction" page
2. Set prediction parameters:
   - Store ID (1-20)
   - Week of year (1-52)
   - Month (1-12)
   - Environmental factors (Temperature, Fuel Price, CPI, Unemployment)
   - Holiday flag
3. Choose prediction type:
   - Single Week Prediction
   - Monthly Prediction (4 weeks)
   - Quarterly Prediction (12 weeks)
4. Click "🎯 Generate Predictions"
5. View results with historical comparison histograms

### 3. Model Performance
1. Visit "Model Performance" page
2. Review model metrics and statistics
3. Analyze feature importance or coefficients
4. Understand model behavior and reliability

## 🧠 Machine Learning Approach

### Data Preprocessing
- **Missing Value Handling**: Store-specific median imputation
- **Outlier Treatment**: IQR-based capping instead of removal
- **Date Processing**: Extract temporal features (year, month, week, quarter)

### Feature Engineering
- **Lag Features**: Previous 1, 2, 4, and 8 weeks sales
- **Moving Averages**: 4, 8, and 12-week rolling averages
- **Cyclical Encoding**: Sine/cosine transformation for seasonal patterns
- **Store Statistics**: Historical mean, std, min, max per store
- **Economic Interactions**: Fuel/CPI ratios, temperature-unemployment interactions
- **Holiday Effects**: Enhanced holiday impact modeling

### Model Selection
- **Ensemble Methods**: Random Forest and Gradient Boosting for non-linear patterns
- **Linear Models**: Ridge and Linear Regression for interpretability
- **Cross-Validation**: 5-fold CV for robust performance estimation
- **Hyperparameter Tuning**: Grid search for optimal parameters

### Evaluation Metrics
- **R² Score**: Coefficient of determination
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Square Error
- **Cross-Validation Score**: Average performance across folds

## 📊 Key Features

### Advanced Visualizations
- **Histogram Comparisons**: Predictions vs historical sales distribution
- **Time Series Plots**: Sales trends and seasonality
- **Box Plots**: Store performance distribution
- **Feature Importance**: Model interpretability

### Prediction Types
- **Weekly**: Individual week forecasting
- **Monthly**: 4-week aggregated predictions
- **Quarterly**: 12-week trend analysis with monthly breakdowns

### Statistical Analysis
- **Historical Comparison**: Automatic comparison with past performance
- **Confidence Metrics**: Model reliability indicators
- **Performance Tracking**: Comprehensive model evaluation

## 🎨 User Interface

- **Intuitive Navigation**: Three main sections with clear purpose
- **Interactive Controls**: Sliders, dropdowns, and buttons for easy parameter adjustment
- **Real-time Feedback**: Progress indicators and success/error messages
- **Responsive Design**: Works on different screen sizes
- **Professional Styling**: Clean, modern interface with emojis and colors

## 🔧 Technical Details

### Algorithm Selection
The application automatically selects the best performing algorithm based on R² score:
1. **Random Forest**: Handles non-linear relationships and feature interactions
2. **Gradient Boosting**: Sequential learning for complex patterns
3. **Ridge Regression**: Regularized linear model for stable predictions
4. **Linear Regression**: Baseline interpretable model

### Overfitting Prevention
- Cross-validation during training
- Regularization in linear models
- Feature selection based on importance
- Hyperparameter tuning with validation sets

### Performance Optimization
- Efficient data processing with pandas
- Vectorized operations with NumPy
- Cached model training results
- Streamlit session state management

## 📈 Business Value

- **Accurate Forecasting**: Predict sales with high confidence
- **Inventory Management**: Optimize stock levels based on predictions
- **Resource Planning**: Allocate staff and resources efficiently
- **Performance Monitoring**: Compare actual vs predicted sales
- **Strategic Planning**: Long-term business decision support

## 🚀 Future Enhancements

- **Real-time Data Integration**: Connect to live sales data
- **Advanced Models**: Deep learning and ensemble methods
- **Automated Retraining**: Periodic model updates
- **Alert System**: Notifications for unusual predictions
- **Export Functionality**: Download predictions and reports

## 📞 Support

For questions or issues:
1. Check the application logs in the terminal
2. Verify data format matches the expected CSV structure
3. Ensure all dependencies are properly installed
4. Review the model training output for any errors

---

**Built with ❤️ using Streamlit, Scikit-learn, and Plotly**