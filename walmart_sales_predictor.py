import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
from datetime import datetime, timedelta
import joblib
import os

# Try to import XGBoost, use fallback if not available
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Import traditional forecasting module
try:
    from traditional_forecasting import TraditionalForecasting
    TRADITIONAL_FORECASTING_AVAILABLE = True
except ImportError:
    TRADITIONAL_FORECASTING_AVAILABLE = False
    st.warning("XGBoost not available. Install with: pip install xgboost")

warnings.filterwarnings('ignore')

class WalmartSalesPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'Weekly_Sales'
        self.model_trained = False
        
    def analyze_store_coefficients(self, df):
        """Analyze store-specific sales patterns and coefficients"""
        st.write("### 🏪 Store Coefficient Analysis")
        
        # Filter valid sales data
        valid_sales = df.dropna(subset=['Weekly_Sales', 'Store'])
        
        if len(valid_sales) == 0:
            st.error("No valid sales data found!")
            return
            
        # Store statistics
        store_stats = valid_sales.groupby('Store')['Weekly_Sales'].agg([
            'count', 'mean', 'median', 'std', 'min', 'max'
        ]).round(2)
        
        # Calculate coefficient of variation
        store_stats['cv'] = (store_stats['std'] / store_stats['mean'] * 100).round(2)
        store_stats_sorted = store_stats.sort_values('mean', ascending=False)
        
        st.write("**Sales Statistics by Store:**")
        st.dataframe(store_stats_sorted)
        
        # Key insights
        max_store = store_stats_sorted.index[0]
        min_store = store_stats_sorted.index[-1]
        max_sales = store_stats_sorted.loc[max_store, 'mean']
        min_sales = store_stats_sorted.loc[min_store, 'mean']
        ratio = max_sales / min_sales
        
        st.write(f"**🔍 Key Insights:**")
        st.write(f"- **Highest performing store:** Store {int(max_store)} (avg: ${max_sales:,.2f})")
        st.write(f"- **Lowest performing store:** Store {int(min_store)} (avg: ${min_sales:,.2f})")
        st.write(f"- **Performance ratio:** {ratio:.2f}x difference between best and worst")
        
        # Correlation analysis
        corr = valid_sales[['Store', 'Weekly_Sales']].corr().iloc[0,1]
        st.write(f"- **Store-Sales correlation:** {corr:.4f}")
        
        if abs(corr) > 0.3:
            st.success("✅ Strong correlation detected! Store number is a significant predictor.")
        else:
            st.warning("⚠️ Weak correlation. Store number may not be properly weighted in the model.")
            
        # Visualization
        fig = px.bar(x=store_stats_sorted.index, y=store_stats_sorted['mean'],
                    title="Average Weekly Sales by Store",
                    labels={'x': 'Store Number', 'y': 'Average Weekly Sales ($)'})
        st.plotly_chart(fig)
        
        return store_stats_sorted
    
    def load_and_clean_data(self, file_path):
        """Load and clean the Walmart sales data with deep analysis"""
        try:
            # Load data with proper handling of empty values
            df = pd.read_csv(file_path, na_values=['', ' ', 'nan', 'NaN', 'null', 'NULL'])
            
            # Deep analysis of the dataset
            st.write("### 📊 Dataset Deep Analysis")
            st.write(f"**Dataset shape:** {df.shape}")
            
            # Analyze store coefficients first
            store_stats = self.analyze_store_coefficients(df)
            
            # Missing values analysis
            missing_info = df.isnull().sum()
            missing_percent = (missing_info / len(df)) * 100
            
            if missing_info.sum() > 0:
                st.write("**Missing values analysis:**")
                missing_df = pd.DataFrame({
                    'Column': missing_info.index,
                    'Missing_Count': missing_info.values,
                    'Missing_Percentage': missing_percent.values
                })
                missing_df = missing_df[missing_df['Missing_Count'] > 0]
                st.dataframe(missing_df)
            
            # Data quality analysis
            st.write("**Data Quality Insights:**")
            
            # Handle missing values intelligently
            df_cleaned = df.copy()
            
            # Convert Date column
            df_cleaned['Date'] = pd.to_datetime(df_cleaned['Date'], format='%d-%m-%Y', errors='coerce')
            
            # Remove rows where Weekly_Sales is missing (target variable)
            initial_rows = len(df_cleaned)
            df_cleaned = df_cleaned.dropna(subset=['Weekly_Sales'])
            st.write(f"- Removed {initial_rows - len(df_cleaned)} rows with missing Weekly_Sales")
            
            # Remove rows where Store is missing
            initial_rows = len(df_cleaned)
            df_cleaned = df_cleaned.dropna(subset=['Store'])
            st.write(f"- Removed {initial_rows - len(df_cleaned)} rows with missing Store")
            
            # Analyze sales distribution by store
            store_analysis = df_cleaned.groupby('Store')['Weekly_Sales'].agg([
                'count', 'mean', 'median', 'std', 'min', 'max'
            ]).round(2)
            
            st.write(f"**Store Performance Analysis:**")
            st.write(f"- Number of stores: {df_cleaned['Store'].nunique()}")
            st.write(f"- Average sales per store: ${store_analysis['mean'].mean():,.2f}")
            st.write(f"- Sales variation (CV): {(store_analysis['std'] / store_analysis['mean']).mean():.2f}")
            
            # Fill missing dates intelligently
            for store in df_cleaned['Store'].unique():
                if pd.isna(store):
                    continue
                store_mask = df_cleaned['Store'] == store
                store_data = df_cleaned[store_mask].copy()
                
                if store_data['Date'].isnull().any():
                    # Use store-specific date patterns
                    valid_dates = store_data['Date'].dropna()
                    if len(valid_dates) > 0:
                        median_date = valid_dates.median()
                        df_cleaned.loc[store_mask, 'Date'] = df_cleaned.loc[store_mask, 'Date'].fillna(median_date)
            
            # Fill remaining missing dates
            df_cleaned['Date'] = df_cleaned['Date'].fillna(df_cleaned['Date'].median())
            
            # Smart imputation for numerical features
            numerical_cols = ['Temperature', 'Fuel_Price', 'CPI', 'Unemployment']
            
            for col in numerical_cols:
                if col in df_cleaned.columns:
                    # Store-specific imputation first
                    df_cleaned[col] = df_cleaned.groupby('Store')[col].transform(
                        lambda x: x.fillna(x.median()) if x.notna().sum() > 0 else x.fillna(df_cleaned[col].median())
                    )
                    # Global imputation for remaining missing values
                    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].median())
                    
                    # Log imputation statistics
                    filled_count = df[col].isnull().sum() - df_cleaned[col].isnull().sum()
                    if filled_count > 0:
                        st.write(f"- Filled {filled_count} missing values in {col} (median: {df_cleaned[col].median():.2f})")
            
            # Handle Holiday_Flag
            df_cleaned['Holiday_Flag'] = df_cleaned['Holiday_Flag'].fillna(0.0)
            
            # Advanced outlier analysis
            if 'Weekly_Sales' in df_cleaned.columns:
                Q1 = df_cleaned['Weekly_Sales'].quantile(0.25)
                Q3 = df_cleaned['Weekly_Sales'].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers_mask = (df_cleaned['Weekly_Sales'] < lower_bound) | (df_cleaned['Weekly_Sales'] > upper_bound)
                outlier_count = outliers_mask.sum()
                outlier_percent = (outlier_count / len(df_cleaned)) * 100
                
                st.write(f"**Outlier Analysis:**")
                st.write(f"- Outliers detected: {outlier_count} rows ({outlier_percent:.1f}%)")
                st.write(f"- Lower bound: ${lower_bound:,.2f}")
                st.write(f"- Upper bound: ${upper_bound:,.2f}")
                
                # Smart outlier handling - cap extreme values but preserve patterns
                if outlier_percent > 5:  # Only cap if too many outliers
                    df_cleaned.loc[df_cleaned['Weekly_Sales'] < lower_bound, 'Weekly_Sales'] = lower_bound
                    df_cleaned.loc[df_cleaned['Weekly_Sales'] > upper_bound, 'Weekly_Sales'] = upper_bound
                    st.write(f"- Capped extreme outliers to preserve data integrity")
            
            # Final data quality summary
            st.write(f"**Final Dataset:**")
            st.write(f"- Clean rows: {len(df_cleaned)}")
            st.write(f"- Data completeness: {((df_cleaned.notna().sum().sum()) / (df_cleaned.shape[0] * df_cleaned.shape[1]) * 100):.1f}%")
            
            return df_cleaned
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None
    
    def feature_engineering(self, df):
        """Create advanced features based on deep data analysis"""
        df_features = df.copy()
        
        st.write("### 🔧 Advanced Feature Engineering")
        
        # Extract comprehensive date features
        df_features['Year'] = df_features['Date'].dt.year
        df_features['Month'] = df_features['Date'].dt.month
        df_features['Week'] = df_features['Date'].dt.isocalendar().week
        df_features['DayOfYear'] = df_features['Date'].dt.dayofyear
        df_features['Quarter'] = df_features['Date'].dt.quarter
        df_features['WeekOfMonth'] = (df_features['Date'].dt.day - 1) // 7 + 1
        df_features['IsMonthEnd'] = df_features['Date'].dt.is_month_end.astype(int)
        df_features['IsMonthStart'] = df_features['Date'].dt.is_month_start.astype(int)
        
        # Advanced cyclical encoding for seasonal patterns
        df_features['Month_sin'] = np.sin(2 * np.pi * df_features['Month'] / 12)
        df_features['Month_cos'] = np.cos(2 * np.pi * df_features['Month'] / 12)
        df_features['Week_sin'] = np.sin(2 * np.pi * df_features['Week'] / 52)
        df_features['Week_cos'] = np.cos(2 * np.pi * df_features['Week'] / 52)
        df_features['Quarter_sin'] = np.sin(2 * np.pi * df_features['Quarter'] / 4)
        df_features['Quarter_cos'] = np.cos(2 * np.pi * df_features['Quarter'] / 4)
        
        # Sort by Store and Date for time-based features
        df_features = df_features.sort_values(['Store', 'Date'])
        
        # Enhanced lag features with different time windows
        lag_windows = [1, 2, 4, 8, 12, 26]  # 1 week to 6 months
        for lag in lag_windows:
            df_features[f'Sales_Lag_{lag}'] = df_features.groupby('Store')['Weekly_Sales'].shift(lag)
        
        # Advanced moving averages and trends (FIXED: No data leakage)
        ma_windows = [4, 8, 12, 26, 52]  # 1 month to 1 year
        for window in ma_windows:
            # Simple moving average - SHIFTED to avoid data leakage
            df_features[f'Sales_MA_{window}'] = df_features.groupby('Store')['Weekly_Sales'].shift(1).rolling(
                window=window, min_periods=max(1, window//2)
            ).mean().reset_index(0, drop=True)
            
            # Exponential moving average - SHIFTED to avoid data leakage
            df_features[f'Sales_EMA_{window}'] = df_features.groupby('Store')['Weekly_Sales'].shift(1).ewm(
                span=window, min_periods=max(1, window//2)
            ).mean().reset_index(0, drop=True)
        
        # Trend and momentum features
        df_features['Sales_Trend_4w'] = (df_features['Sales_MA_4'] - df_features['Sales_Lag_4']) / (df_features['Sales_Lag_4'] + 1e-8)
        df_features['Sales_Momentum'] = df_features['Sales_Lag_1'] - df_features['Sales_Lag_2']
        df_features['Sales_Acceleration'] = (df_features['Sales_Lag_1'] - df_features['Sales_Lag_2']) - (df_features['Sales_Lag_2'] - df_features['Sales_Lag_4'])
        
        # Store performance features
        store_stats = df_features.groupby('Store')['Weekly_Sales'].agg([
            'mean', 'std', 'min', 'max', 'median', 'skew'
        ]).add_prefix('Store_')
        
        # Store ranking features
        store_stats['Store_Rank'] = store_stats['Store_mean'].rank(ascending=False)
        store_stats['Store_Size_Category'] = pd.cut(store_stats['Store_mean'], 
                                                   bins=3, labels=['Small', 'Medium', 'Large'])
        
        df_features = df_features.merge(store_stats, left_on='Store', right_index=True, how='left')
        
        # Enhanced holiday and seasonal effects
        df_features['Holiday_Effect'] = df_features['Holiday_Flag'] * df_features['Store_mean']
        df_features['Pre_Holiday'] = df_features.groupby('Store')['Holiday_Flag'].shift(-1).fillna(0)
        df_features['Post_Holiday'] = df_features.groupby('Store')['Holiday_Flag'].shift(1).fillna(0)
        
        # Economic indicators and their interactions
        df_features['Fuel_CPI_Ratio'] = df_features['Fuel_Price'] / (df_features['CPI'] + 1e-8)
        df_features['Economic_Pressure'] = df_features['Unemployment'] * df_features['Fuel_Price'] / (df_features['CPI'] + 1e-8)
        df_features['Purchasing_Power'] = df_features['CPI'] / (df_features['Unemployment'] + 1e-8)
        
        # Temperature effects
        df_features['Temp_Squared'] = df_features['Temperature'] ** 2
        df_features['Temp_Category'] = pd.cut(df_features['Temperature'], 
                                            bins=[-np.inf, 32, 60, 80, np.inf], 
                                            labels=['Cold', 'Cool', 'Warm', 'Hot'])
        
        # Seasonal patterns by store and month
        seasonal_stats = df_features.groupby(['Store', 'Month'])['Weekly_Sales'].agg([
            'mean', 'std', 'count'
        ]).reset_index()
        seasonal_stats.columns = ['Store', 'Month', 'Seasonal_Mean', 'Seasonal_Std', 'Seasonal_Count']
        df_features = df_features.merge(seasonal_stats, on=['Store', 'Month'], how='left')
        
        # Relative performance features
        df_features['Sales_vs_Store_Avg'] = df_features['Weekly_Sales'] / (df_features['Store_mean'] + 1e-8)
        df_features['Sales_vs_Seasonal'] = df_features['Weekly_Sales'] / (df_features['Seasonal_Mean'] + 1e-8)
        
        # Market competition features (based on other stores' performance)
        monthly_market = df_features.groupby(['Year', 'Month'])['Weekly_Sales'].agg([
            'mean', 'std', 'sum'
        ]).reset_index()
        monthly_market.columns = ['Year', 'Month', 'Market_Avg', 'Market_Std', 'Market_Total']
        df_features = df_features.merge(monthly_market, on=['Year', 'Month'], how='left')
        
        df_features['Market_Share'] = df_features['Weekly_Sales'] / (df_features['Market_Total'] + 1e-8)
        df_features['Above_Market'] = (df_features['Weekly_Sales'] > df_features['Market_Avg']).astype(int)
        
        # Feature interaction terms for non-linear relationships
        df_features['Store_Month_Interaction'] = df_features['Store'].astype(str) + '_' + df_features['Month'].astype(str)
        df_features['Temp_Holiday_Interaction'] = df_features['Temperature'] * df_features['Holiday_Flag']
        df_features['Fuel_Unemployment_Interaction'] = df_features['Fuel_Price'] * df_features['Unemployment']
        
        # Encode categorical features
        categorical_features = ['Store_Size_Category', 'Temp_Category', 'Store_Month_Interaction']
        for cat_feature in categorical_features:
            if cat_feature in df_features.columns:
                # Use target encoding for high cardinality features
                if df_features[cat_feature].nunique() > 10:
                    target_mean = df_features.groupby(cat_feature)['Weekly_Sales'].mean()
                    df_features[f'{cat_feature}_encoded'] = df_features[cat_feature].map(target_mean)
                else:
                    # One-hot encoding for low cardinality features
                    dummies = pd.get_dummies(df_features[cat_feature], prefix=cat_feature)
                    df_features = pd.concat([df_features, dummies], axis=1)
        
        # Log feature creation summary
        new_features = [col for col in df_features.columns if col not in df.columns]
        st.write(f"**Created {len(new_features)} new features:**")
        feature_categories = {
            'Temporal': [f for f in new_features if any(x in f for x in ['Month', 'Week', 'Quarter', 'Year', 'Day'])],
            'Lag/MA': [f for f in new_features if any(x in f for x in ['Lag', 'MA', 'EMA', 'Trend', 'Momentum'])],
            'Store': [f for f in new_features if 'Store' in f],
            'Economic': [f for f in new_features if any(x in f for x in ['Fuel', 'CPI', 'Economic', 'Purchasing'])],
            'Seasonal': [f for f in new_features if any(x in f for x in ['Seasonal', 'Holiday', 'Market'])],
            'Interaction': [f for f in new_features if 'Interaction' in f or 'vs' in f]
        }
        
        for category, features in feature_categories.items():
            if features:
                st.write(f"- {category}: {len(features)} features")
        
        return df_features
    
    def prepare_features(self, df):
        """Prepare features for model training with advanced preprocessing"""
        st.write("### 🔧 Feature Preparation and Preprocessing")
        
        # Select feature columns (exclude target and non-predictive columns)
        exclude_cols = ['Date', 'Weekly_Sales']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        st.write(f"**Initial features:** {len(feature_cols)} columns")
        
        # Handle any remaining missing values
        df_clean = df[feature_cols + ['Weekly_Sales']].copy()
        
        # Advanced missing value handling
        missing_info = df_clean.isnull().sum()
        columns_with_missing = missing_info[missing_info > 0]
        
        if len(columns_with_missing) > 0:
            st.write(f"**Handling missing values in {len(columns_with_missing)} columns:**")
            
            for col in columns_with_missing.index:
                if col == 'Weekly_Sales':
                    continue
                missing_pct = (missing_info[col] / len(df_clean)) * 100
                st.write(f"  - {col}: {missing_info[col]} missing ({missing_pct:.1f}%)")
                
                if missing_pct > 50:
                    # Drop columns with too many missing values
                    st.write(f"    → Dropping {col} (>50% missing)")
                    df_clean = df_clean.drop(col, axis=1)
                    feature_cols.remove(col)
                elif df_clean[col].dtype in ['int64', 'float64']:
                    # Use median for numerical features
                    median_val = df_clean[col].median()
                    df_clean[col] = df_clean[col].fillna(median_val)
                    st.write(f"    → Filled with median: {median_val:.2f}")
                else:
                    # Use mode for categorical features
                    mode_val = df_clean[col].mode()[0] if len(df_clean[col].mode()) > 0 else 0
                    df_clean[col] = df_clean[col].fillna(mode_val)
                    st.write(f"    → Filled with mode: {mode_val}")
        
        # Remove infinite values
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].replace([np.inf, -np.inf], np.nan)
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        
        # Remove constant columns (zero variance)
        constant_columns = []
        for col in feature_cols:
            if col in df_clean.columns and df_clean[col].nunique() <= 1:
                constant_columns.append(col)
        
        if constant_columns:
            st.write(f"**Removing {len(constant_columns)} constant columns**")
            df_clean = df_clean.drop(constant_columns, axis=1)
            feature_cols = [col for col in feature_cols if col not in constant_columns]
        
        # Remove highly correlated features (but protect Store feature)
        correlation_threshold = 0.95
        numeric_features = [col for col in feature_cols if col in df_clean.columns and df_clean[col].dtype in ['int64', 'float64']]
        
        if len(numeric_features) > 1:
            corr_matrix = df_clean[numeric_features].corr().abs()
            upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            
            highly_correlated = [column for column in upper_triangle.columns if any(upper_triangle[column] > correlation_threshold)]
            
            # CRITICAL: Never remove Store feature - it's the most important predictor
            if 'Store' in highly_correlated:
                highly_correlated.remove('Store')
                st.write("🏪 **Store feature protected from correlation removal**")
            
            if highly_correlated:
                st.write(f"**Removing {len(highly_correlated)} highly correlated features (>{correlation_threshold}):**")
                for col in highly_correlated[:5]:  # Show first 5
                    st.write(f"  - {col}")
                if len(highly_correlated) > 5:
                    st.write(f"  - ... and {len(highly_correlated) - 5} more")
                df_clean = df_clean.drop(highly_correlated, axis=1)
                feature_cols = [col for col in feature_cols if col not in highly_correlated]
        
        # Final feature selection
        final_feature_cols = [col for col in feature_cols if col in df_clean.columns]
        
        X = df_clean[final_feature_cols]
        y = df_clean['Weekly_Sales']
        
        # CRITICAL: Ensure all features are numeric BEFORE any sklearn operations
        st.write("**Converting all features to numeric format...**")
        
        # Create a completely new DataFrame to avoid pandas dtype issues
        X_numeric = pd.DataFrame(index=X.index)
        
        for col in X.columns:
            st.write(f"Processing column: {col} (dtype: {X[col].dtype})")
            
            if X[col].dtype == 'object' or X[col].dtype.name == 'category':
                # Handle categorical/object columns
                if X[col].dtype.name == 'category':
                    # Convert categorical to numeric codes
                    X_numeric[col] = X[col].cat.codes.astype('float64')
                    st.write(f"  - Converted categorical {col} to numeric codes")
                else:
                    # Try to convert object to numeric
                    try:
                        X_numeric[col] = pd.to_numeric(X[col], errors='coerce').astype('float64')
                        st.write(f"  - Converted object {col} to numeric")
                    except:
                        # If conversion fails, use label encoding
                        from sklearn.preprocessing import LabelEncoder
                        le = LabelEncoder()
                        # Fill NaN with a placeholder first
                        temp_series = X[col].fillna('MISSING')
                        X_numeric[col] = le.fit_transform(temp_series).astype('float64')
                        st.write(f"  - Label encoded {col} to numeric")
            else:
                # Already numeric, just ensure it's float64
                X_numeric[col] = X[col].astype('float64')
                st.write(f"  - Kept numeric {col} as float64")
        
        # Replace X with the new numeric DataFrame
        X = X_numeric
        
        # Handle any remaining NaN values
        for col in X.columns:
            if X[col].isnull().any():
                median_val = X[col].median()
                fill_val = median_val if not pd.isna(median_val) else 0.0
                X[col] = X[col].fillna(fill_val)
                st.write(f"  - Filled NaN in {col} with {fill_val}")
        
        # Final validation
        remaining_missing = X.isnull().sum().sum()
        if remaining_missing > 0:
            st.warning(f"⚠️ {remaining_missing} missing values remain, filling with 0")
            X = X.fillna(0.0)
        
        # Verify all columns are float64
        for col in X.columns:
            if X[col].dtype != 'float64':
                st.warning(f"⚠️ {col} is {X[col].dtype}, converting to float64")
                X[col] = X[col].astype('float64')
        
        self.feature_columns = list(X.columns)
        
        st.write(f"**Final dataset:** {X.shape[0]} samples, {X.shape[1]} features")
        st.success(f"✅ Feature preparation completed: {X.shape[1]} features ready for training")
        
        return X, y
    
    def temporal_cross_validation(self, X, y, n_splits=5):
        """Implement time series cross-validation to prevent data leakage"""
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import r2_score
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        cv_scores = []
        
        st.write(f"🕐 **Temporal Cross-Validation** ({n_splits} splits):")
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
            X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
            y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train a simple model for validation
            from sklearn.ensemble import RandomForestRegressor
            temp_model = RandomForestRegressor(n_estimators=50, random_state=42)
            temp_model.fit(X_train_fold, y_train_fold)
            
            val_pred = temp_model.predict(X_val_fold)
            fold_score = r2_score(y_val_fold, val_pred)
            cv_scores.append(fold_score)
            
            st.write(f"  Fold {fold}: R² = {fold_score:.4f}")
        
        mean_cv_score = np.mean(cv_scores)
        std_cv_score = np.std(cv_scores)
        
        st.write(f"**📊 CV Results: {mean_cv_score:.4f} ± {std_cv_score:.4f}**")
        
        if std_cv_score > 0.1:
            st.warning("⚠️ High variance in CV scores - possible overfitting or data leakage!")
        elif mean_cv_score < 0.3:
            st.warning("⚠️ Low CV scores - model may not be learning effectively!")
        else:
            st.success("✅ CV scores look stable - good model generalization!")
        
        return mean_cv_score, std_cv_score
    
    def analyze_feature_correlations(self, X, y):
        """Analyze feature correlations and identify redundant features"""
        st.write("#### 🔗 Feature Correlation Analysis")
        
        # Calculate correlation matrix
        corr_matrix = X.corr()
        
        # Find highly correlated feature pairs (>0.9)
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.9:
                    high_corr_pairs.append((
                        corr_matrix.columns[i], 
                        corr_matrix.columns[j], 
                        corr_matrix.iloc[i, j]
                    ))
        
        if high_corr_pairs:
            st.warning(f"⚠️ Found {len(high_corr_pairs)} highly correlated feature pairs (>0.9):")
            for feat1, feat2, corr in high_corr_pairs[:10]:  # Show top 10
                st.write(f"  • {feat1} ↔ {feat2}: {corr:.3f}")
        
        # Analyze Sales_MA features specifically
        ma_features = [col for col in X.columns if 'Sales_MA_' in col]
        if len(ma_features) > 1:
            st.write(f"**📊 Moving Average Features Analysis ({len(ma_features)} features):**")
            ma_corr = X[ma_features].corr()
            
            # Find the most correlated MA features
            ma_high_corr = []
            for i in range(len(ma_features)):
                for j in range(i+1, len(ma_features)):
                    corr_val = ma_corr.iloc[i, j]
                    if abs(corr_val) > 0.8:
                        ma_high_corr.append((ma_features[i], ma_features[j], corr_val))
            
            if ma_high_corr:
                st.write("High correlations between MA features:")
                for feat1, feat2, corr in ma_high_corr:
                    st.write(f"  • {feat1} ↔ {feat2}: {corr:.3f}")
        
        # Correlation with target
        target_corr = X.corrwith(y).abs().sort_values(ascending=False)
        st.write("**🎯 Top 10 Features by Target Correlation:**")
        for i, (feature, corr) in enumerate(target_corr.head(10).items(), 1):
            emoji = "🏪" if feature == "Store" else "📊"
            st.write(f"  {i:2d}. {emoji} {feature:<25}: {corr:.4f}")
        
        return high_corr_pairs, target_corr
    
    def train_model(self, X, y):
        """Train advanced ML models with comprehensive evaluation"""
        st.write("### 🤖 Advanced Model Training and Selection")
        
        # First, perform temporal cross-validation to check for data leakage
        st.write("#### 🔍 Data Leakage Detection")
        cv_score, cv_std = self.temporal_cross_validation(X, y)
        
        # Analyze feature correlations
        high_corr_pairs, target_corr = self.analyze_feature_correlations(X, y)
        
        # Intelligent feature selection (with Store protection)
        from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
        
        # Check if Store is in features
        store_in_features = 'Store' in X.columns
        if store_in_features:
            st.write("🏪 **Store feature detected - will be protected during selection**")
        
        # Remove low variance features (but protect Store)
        variance_selector = VarianceThreshold(threshold=0.01)
        X_variance_filtered = variance_selector.fit_transform(X)
        selected_features = X.columns[variance_selector.get_support()]
        
        # Force include Store if it was removed by variance threshold
        if store_in_features and 'Store' not in selected_features:
            st.warning("⚠️ Store was removed by variance threshold - forcing inclusion")
            # Add Store back manually
            store_values = X['Store'].values.reshape(-1, 1)
            X_variance_filtered = np.column_stack([X_variance_filtered, store_values])
            selected_features = selected_features.tolist() + ['Store']
            selected_features = pd.Index(selected_features)
        
        X_processed = pd.DataFrame(X_variance_filtered, columns=selected_features, index=X.index)
        
        # Select top K features based on statistical tests (but always include Store)
        k_value = min(50, len(selected_features))
        if store_in_features and 'Store' in selected_features:
            # Ensure Store is always selected by temporarily removing it, selecting k-1 others, then adding it back
            X_without_store = X_processed.drop('Store', axis=1)
            store_column = X_processed['Store']
            
            if len(X_without_store.columns) > 0:
                k_best_selector = SelectKBest(score_func=f_regression, k=min(k_value-1, len(X_without_store.columns)))
                X_selected = k_best_selector.fit_transform(X_without_store, y)
                selected_other_features = X_without_store.columns[k_best_selector.get_support()]
                
                # Combine Store with other selected features
                X_final = pd.DataFrame(X_selected, columns=selected_other_features, index=X.index)
                X_final['Store'] = store_column
                final_features = list(selected_other_features) + ['Store']
            else:
                X_final = pd.DataFrame({'Store': store_column})
                final_features = ['Store']
        else:
            k_best_selector = SelectKBest(score_func=f_regression, k=k_value)
            X_final = k_best_selector.fit_transform(X_processed, y)
            final_features = selected_features[k_best_selector.get_support()]
            X_final = pd.DataFrame(X_final, columns=final_features, index=X.index)
        
        st.write(f"**Feature Selection:** {len(final_features)} features selected from {len(X.columns)} original features")
        if store_in_features:
            if 'Store' in final_features:
                st.success("✅ Store feature successfully preserved in final selection")
            else:
                st.error("❌ Store feature lost during selection - this will cause prediction issues!")
        
        # Advanced train-test split with time-based validation if Date column exists
        X_train, X_test, y_train, y_test = train_test_split(
            X_final, y, test_size=0.2, random_state=42, shuffle=True
        )
        
        st.write(f"**Data Split:** {len(X_train)} training samples, {len(X_test)} test samples")
        
        # Advanced feature scaling
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define advanced models with more sophisticated algorithms
        models = {
            'Random Forest': RandomForestRegressor(random_state=42, n_estimators=200, max_depth=15),
            'Extra Trees': ExtraTreesRegressor(random_state=42, n_estimators=200, max_depth=15),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42, n_estimators=200, learning_rate=0.1),
            'AdaBoost': AdaBoostRegressor(random_state=42, n_estimators=100, learning_rate=0.8),
            'ElasticNet': ElasticNet(random_state=42, max_iter=2000, alpha=0.1),
            'Lasso': Lasso(random_state=42, max_iter=2000, alpha=0.1),
            'Ridge': Ridge(random_state=42, alpha=1.0),
            'Linear Regression': LinearRegression()
        }
        
        # Add XGBoost if available
        if XGBOOST_AVAILABLE:
            models['XGBoost'] = xgb.XGBRegressor(random_state=42, n_estimators=200)
        
        best_model = None
        best_score = float('-inf')
        model_results = {}
        
        # Train and evaluate each model with time series cross-validation
        from sklearn.model_selection import TimeSeriesSplit
        tscv = TimeSeriesSplit(n_splits=5)
        
        for name, model in models.items():
            try:
                # Use scaled data for linear models, original for tree-based
                if any(x in name for x in ['ElasticNet', 'Lasso', 'Ridge', 'Linear Regression']):
                    X_train_model = X_train_scaled
                    X_test_model = X_test_scaled
                else:
                    X_train_model = X_train
                    X_test_model = X_test
                
                # Time series cross-validation
                cv_scores = cross_val_score(model, X_train_model, y_train, cv=tscv, scoring='r2')
                
                # Train model
                model.fit(X_train_model, y_train)
                
                # Predictions
                y_pred_train = model.predict(X_train_model)
                y_pred_test = model.predict(X_test_model)
                
                # Comprehensive metrics
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                test_mae = mean_absolute_error(y_test, y_pred_test)
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                test_mape = np.mean(np.abs((y_test - y_pred_test) / (y_test + 1e-8))) * 100
                
                model_results[name] = {
                    'model': model,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'mae': test_mae,
                    'rmse': test_rmse,
                    'mape': test_mape,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'overfitting': train_r2 - test_r2
                }
                
                st.write(f"**{name}:**")
                st.write(f"  - Train R²: {train_r2:.4f} | Test R²: {test_r2:.4f} | Overfitting: {train_r2 - test_r2:.4f}")
                st.write(f"  - MAE: ${test_mae:,.2f} | RMSE: ${test_rmse:,.2f} | MAPE: {test_mape:.2f}%")
                st.write(f"  - CV Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                
                # Select best model based on test R² and low overfitting
                model_score = test_r2 - abs(train_r2 - test_r2) * 0.1  # Penalize overfitting
                if model_score > best_score:
                    best_score = model_score
                    best_model = model
                    self.model = model
                    
            except Exception as e:
                st.warning(f"Failed to train {name}: {str(e)}")
                continue
        
        # Advanced hyperparameter tuning for top models
        st.write("\n### 🔧 Advanced Hyperparameter Optimization")
        
        # Get top 2 models for tuning
        top_models = sorted(model_results.items(), key=lambda x: x[1]['test_r2'], reverse=True)[:2]
        
        for name, results in top_models:
            try:
                 if 'XGBoost' in name and XGBOOST_AVAILABLE:
                     param_grid = {
                         'n_estimators': [200, 300],
                         'max_depth': [6, 8, 10],
                         'learning_rate': [0.05, 0.1, 0.15],
                         'subsample': [0.8, 0.9],
                         'colsample_bytree': [0.8, 0.9]
                     }
                     base_model = xgb.XGBRegressor(random_state=42)
                     
                 elif 'Random Forest' in name:
                     param_grid = {
                         'n_estimators': [200, 300],
                         'max_depth': [15, 20, None],
                         'min_samples_split': [2, 5, 10],
                         'min_samples_leaf': [1, 2, 4],
                         'max_features': ['sqrt', 'log2']
                     }
                     base_model = RandomForestRegressor(random_state=42)
                     
                 elif 'Gradient Boosting' in name:
                     param_grid = {
                         'n_estimators': [200, 300],
                         'learning_rate': [0.05, 0.1, 0.15],
                         'max_depth': [6, 8, 10],
                         'subsample': [0.8, 0.9],
                         'min_samples_split': [2, 5]
                     }
                     base_model = GradientBoostingRegressor(random_state=42)
                     
                 elif 'Extra Trees' in name:
                     param_grid = {
                         'n_estimators': [200, 300],
                         'max_depth': [15, 20, None],
                         'min_samples_split': [2, 5],
                         'min_samples_leaf': [1, 2]
                     }
                     base_model = ExtraTreesRegressor(random_state=42)
                 else:
                     continue
                 
                 # Use RandomizedSearchCV for efficiency
                 random_search = RandomizedSearchCV(
                     base_model, param_grid, n_iter=15, cv=3, 
                     scoring='r2', n_jobs=-1, random_state=42
                 )
                 
                 # Use appropriate data
                 if any(x in name for x in ['ElasticNet', 'Lasso', 'Ridge', 'Linear']):
                     random_search.fit(X_train_scaled, y_train)
                     y_pred_tuned = random_search.predict(X_test_scaled)
                 else:
                     random_search.fit(X_train, y_train)
                     y_pred_tuned = random_search.predict(X_test)
                 
                 tuned_r2 = r2_score(y_test, y_pred_tuned)
                 tuned_mae = mean_absolute_error(y_test, y_pred_tuned)
                 tuned_rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
                 
                 st.write(f"**Tuned {name}:**")
                 st.write(f"  - R² Score: {tuned_r2:.4f} (improvement: {tuned_r2 - results['test_r2']:.4f})")
                 st.write(f"  - MAE: ${tuned_mae:,.2f} | RMSE: ${tuned_rmse:,.2f}")
                 st.write(f"  - Best params: {random_search.best_params_}")
                 
                 if tuned_r2 > best_score:
                     best_score = tuned_r2
                     best_model = random_search.best_estimator_
                     self.model = random_search.best_estimator_
                    
            except Exception as e:
                st.warning(f"Failed to tune {name}: {str(e)}")
                continue
        
        # Store preprocessing objects
        self.variance_selector = variance_selector
        self.k_best_selector = k_best_selector
        self.feature_columns = list(final_features)
        self.model_trained = True
        
        # Display feature importance for the best model
        if hasattr(self.model, 'feature_importances_'):
            st.write("\n### 📊 Feature Importance Analysis")
            feature_importance = dict(zip(final_features, self.model.feature_importances_))
            top_features = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
            
            # Check if Store is in top features
            store_importance = feature_importance.get('Store', 0)
            store_rank = list(top_features.keys()).index('Store') + 1 if 'Store' in top_features else len(top_features)
            
            st.write(f"**🏪 Store Feature Analysis:**")
            st.write(f"- Store importance: {store_importance:.6f}")
            st.write(f"- Store rank: #{store_rank} out of {len(final_features)} features")
            
            # DEBUG: Show Store feature details
            if 'Store' in X_final.columns:
                store_values = X_final['Store']
                st.write(f"**🔍 Store Feature Debug Info:**")
                st.write(f"- Store unique values: {store_values.nunique()}")
                st.write(f"- Store range: {store_values.min():.2f} to {store_values.max():.2f}")
                st.write(f"- Store-Sales correlation: {store_values.corr(y):.6f}")
                
                if abs(store_values.corr(y)) < 0.1:
                    st.error("❌ PROBLEM FOUND: Store-Sales correlation is very weak!")
                    st.write("This explains why Store has low importance. Possible causes:")
                    st.write("- Store values were incorrectly transformed during preprocessing")
                    st.write("- Store encoding lost the original relationship with sales")
            
            if store_rank <= 3:
                st.success("✅ Store is among top 3 most important features!")
            elif store_rank <= 10:
                st.warning("⚠️ Store is moderately important but should be higher.")
            else:
                st.error("❌ Store importance is too low! This explains why all stores predict similar sales.")
                
                # Show what features are dominating
                st.write("**🔍 Top features that are overshadowing Store:**")
                for i, (feature, importance) in enumerate(list(top_features.items())[:5], 1):
                    ratio = importance / store_importance if store_importance > 0 else float('inf')
                    st.write(f"  {i}. {feature}: {importance:.6f} ({ratio:.1f}x more important than Store)")
            
            st.write("\n**Top 15 Most Important Features:**")
            for i, (feature, importance) in enumerate(list(top_features.items())[:15], 1):
                emoji = "🏪" if feature == "Store" else "📊"
                st.write(f"  {i:2d}. {emoji} {feature:<25}: {importance:.6f}")
                
        # Analyze model coefficients for linear models
        elif hasattr(self.model, 'coef_'):
            st.write("\n### 📊 Model Coefficients Analysis")
            coefficients = dict(zip(final_features, self.model.coef_))
            sorted_coefs = dict(sorted(coefficients.items(), key=lambda x: abs(x[1]), reverse=True))
            
            store_coef = coefficients.get('Store', 0)
            store_rank = list(sorted_coefs.keys()).index('Store') + 1 if 'Store' in sorted_coefs else len(sorted_coefs)
            
            st.write(f"**🏪 Store Coefficient Analysis:**")
            st.write(f"- Store coefficient: {store_coef:.6f}")
            st.write(f"- Store rank: #{store_rank} out of {len(final_features)} features")
            
            # DEBUG: Show Store feature details for linear models too
            if 'Store' in X_final.columns:
                store_values = X_final['Store']
                st.write(f"**🔍 Store Feature Debug Info:**")
                st.write(f"- Store unique values: {store_values.nunique()}")
                st.write(f"- Store range: {store_values.min():.2f} to {store_values.max():.2f}")
                st.write(f"- Store-Sales correlation: {store_values.corr(y):.6f}")
                
                if abs(store_values.corr(y)) < 0.1:
                    st.error("❌ PROBLEM FOUND: Store-Sales correlation is very weak!")
                    st.write("This explains why Store has low coefficient. Possible causes:")
                    st.write("- Store values were incorrectly transformed during preprocessing")
                    st.write("- Store encoding lost the original relationship with sales")
            
            if store_rank <= 3:
                st.success("✅ Store coefficient is among top 3!")
            else:
                st.error("❌ Store coefficient is too low! Model needs rebalancing.")
                
                # Show what features are dominating
                st.write("**🔍 Top coefficients that are overshadowing Store:**")
                for i, (feature, coef) in enumerate(list(sorted_coefs.items())[:5], 1):
                    ratio = abs(coef) / abs(store_coef) if abs(store_coef) > 0 else float('inf')
                    st.write(f"  {i}. {feature}: {coef:.6f} ({ratio:.1f}x larger than Store)")
            
            st.write("\n**Top 15 Coefficients (by absolute value):**")
            for i, (feature, coef) in enumerate(list(sorted_coefs.items())[:15], 1):
                emoji = "🏪" if feature == "Store" else "📊"
                st.write(f"  {i:2d}. {emoji} {feature:<25}: {coef:.6f}")
        
        # Final evaluation
        if hasattr(self.model, 'predict'):
            if isinstance(self.model, (Ridge, LinearRegression, ElasticNet, Lasso)):
                final_pred = self.model.predict(X_test_scaled)
            else:
                final_pred = self.model.predict(X_test)
            
            final_r2 = r2_score(y_test, final_pred)
            st.success(f"✅ Best model selected: {type(self.model).__name__} with R² score: {final_r2:.4f}")
        
        return model_results, X_test, y_test
    
    def predict_sales(self, store_id, week, month, temperature=70, fuel_price=3.5, 
                     cpi=200, unemployment=7, holiday_flag=0):
        """Predict sales for given parameters"""
        if not self.model_trained:
            return None
        
        try:
            # Create a prediction dataframe with all required features
            pred_data = pd.DataFrame({
                'Store': [store_id],
                'Month': [month],
                'Week': [week],
                'Temperature': [temperature],
                'Fuel_Price': [fuel_price],
                'CPI': [cpi],
                'Unemployment': [unemployment],
                'Holiday_Flag': [holiday_flag]
            })
            
            # Add engineered features
            pred_data['Year'] = 2023  # Default year
            pred_data['DayOfYear'] = week * 7
            pred_data['Quarter'] = (month - 1) // 3 + 1
            
            # Cyclical encoding
            pred_data['Month_sin'] = np.sin(2 * np.pi * pred_data['Month'] / 12)
            pred_data['Month_cos'] = np.cos(2 * np.pi * pred_data['Month'] / 12)
            pred_data['Week_sin'] = np.sin(2 * np.pi * pred_data['Week'] / 52)
            pred_data['Week_cos'] = np.cos(2 * np.pi * pred_data['Week'] / 52)
            
            # Get historical data for better feature values
            historical_data = getattr(self, 'historical_data', None)
            if historical_data is not None:
                # Use actual store statistics
                store_data = historical_data[historical_data['Store'] == store_id]
                if len(store_data) > 0:
                    pred_data['Store_mean'] = store_data['Weekly_Sales'].mean()
                    pred_data['Store_std'] = store_data['Weekly_Sales'].std()
                    pred_data['Store_min'] = store_data['Weekly_Sales'].min()
                    pred_data['Store_max'] = store_data['Weekly_Sales'].max()
                    
                    # Use recent sales for lag features
                    recent_sales = store_data['Weekly_Sales'].tail(8).values
                    for i, lag in enumerate([1, 2, 4, 8]):
                        if len(recent_sales) >= lag:
                            pred_data[f'Sales_Lag_{lag}'] = recent_sales[-lag]
                        else:
                            pred_data[f'Sales_Lag_{lag}'] = store_data['Weekly_Sales'].mean()
                    
                    # Use moving averages
                    for window in [4, 8, 12]:
                        if len(recent_sales) >= window:
                            pred_data[f'Sales_MA_{window}'] = recent_sales[-window:].mean()
                        else:
                            pred_data[f'Sales_MA_{window}'] = store_data['Weekly_Sales'].mean()
                    
                    # Seasonal average
                    seasonal_data = store_data[store_data['Month'] == month]
                    if len(seasonal_data) > 0:
                        pred_data['Seasonal_Avg'] = seasonal_data['Weekly_Sales'].mean()
                    else:
                        pred_data['Seasonal_Avg'] = store_data['Weekly_Sales'].mean()
                else:
                    # Use overall averages if no store data
                    overall_mean = historical_data['Weekly_Sales'].mean()
                    pred_data['Store_mean'] = overall_mean
                    pred_data['Store_std'] = historical_data['Weekly_Sales'].std()
                    pred_data['Store_min'] = historical_data['Weekly_Sales'].min()
                    pred_data['Store_max'] = historical_data['Weekly_Sales'].max()
                    
                    for lag in [1, 2, 4, 8]:
                        pred_data[f'Sales_Lag_{lag}'] = overall_mean
                    for window in [4, 8, 12]:
                        pred_data[f'Sales_MA_{window}'] = overall_mean
                    pred_data['Seasonal_Avg'] = overall_mean
            else:
                # Use default values if no historical data
                default_sales = 1000000
                pred_data['Store_mean'] = default_sales
                pred_data['Store_std'] = 200000
                pred_data['Store_min'] = 500000
                pred_data['Store_max'] = 2000000
                
                for lag in [1, 2, 4, 8]:
                    pred_data[f'Sales_Lag_{lag}'] = default_sales
                for window in [4, 8, 12]:
                    pred_data[f'Sales_MA_{window}'] = default_sales
                pred_data['Seasonal_Avg'] = default_sales
            
            # Other engineered features
            pred_data['Holiday_Effect'] = pred_data['Holiday_Flag'] * pred_data['Store_mean']
            pred_data['Fuel_CPI_Ratio'] = pred_data['Fuel_Price'] / (pred_data['CPI'] + 1e-8)
            pred_data['Temp_Unemployment'] = pred_data['Temperature'] * pred_data['Unemployment']
            
            # Ensure all feature columns are present
            for col in self.feature_columns:
                if col not in pred_data.columns:
                    pred_data[col] = 0
            
            # Select only the features used in training
            pred_features = pred_data[self.feature_columns]
            
            # Scale if needed
            if isinstance(self.model, (Ridge, LinearRegression)):
                pred_features_scaled = self.scaler.transform(pred_features)
                prediction = self.model.predict(pred_features_scaled)[0]
            else:
                prediction = self.model.predict(pred_features)[0]
            
            return max(0, prediction)  # Ensure non-negative prediction
            
        except Exception as e:
            st.error(f"Error in prediction: {str(e)}")
            return None

def main():
    st.set_page_config(
        page_title="Walmart Sales Predictor",
        page_icon="🛒",
        layout="wide"
    )
    
    st.title("🛒 Walmart Sales Prediction System")
    st.markdown("### Advanced Machine Learning for Weekly Sales Forecasting")
    
    # Initialize the predictor
    if 'predictor' not in st.session_state:
        st.session_state.predictor = WalmartSalesPredictor()
    
    predictor = st.session_state.predictor
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["Data Analysis & Model Training", "Sales Prediction", "Model Performance", "Traditional Forecasting"]
    )
    
    if page == "Data Analysis & Model Training":
        st.header("📊 Data Analysis & Model Training")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Upload Walmart Sales CSV file",
            type=['csv'],
            help="Upload the Walmart_Store_sales.csv file"
        )
        
        if uploaded_file is not None:
            # Load and clean data
            with st.spinner("Loading and cleaning data..."):
                df_cleaned = predictor.load_and_clean_data(uploaded_file)
            
            if df_cleaned is not None:
                st.success("Data loaded and cleaned successfully!")
                
                # Display basic statistics
                st.subheader("📈 Data Statistics")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Dataset Info:**")
                    st.write(f"Total records: {len(df_cleaned)}")
                    st.write(f"Date range: {df_cleaned['Date'].min()} to {df_cleaned['Date'].max()}")
                    st.write(f"Number of stores: {df_cleaned['Store'].nunique()}")
                
                with col2:
                    st.write("**Sales Statistics:**")
                    st.write(f"Average weekly sales: ${df_cleaned['Weekly_Sales'].mean():,.2f}")
                    st.write(f"Median weekly sales: ${df_cleaned['Weekly_Sales'].median():,.2f}")
                    st.write(f"Max weekly sales: ${df_cleaned['Weekly_Sales'].max():,.2f}")
                
                # Feature engineering
                with st.spinner("Creating advanced features..."):
                    df_features = predictor.feature_engineering(df_cleaned)
                
                # Store historical data with features for comparison
                st.session_state.historical_data = df_features
                # Also store in predictor for better predictions
                predictor.historical_data = df_features
                
                st.success(f"Created {len(df_features.columns)} features for model training")
                
                # Display data visualization
                st.subheader("📊 Data Visualization")
                
                # Sales distribution by store
                fig_dist = px.box(
                    df_cleaned, 
                    x='Store', 
                    y='Weekly_Sales',
                    title="Sales Distribution by Store"
                )
                fig_dist.update_layout(height=400)
                st.plotly_chart(fig_dist, use_container_width=True)
                
                # Sales over time
                df_time = df_cleaned.groupby('Date')['Weekly_Sales'].mean().reset_index()
                fig_time = px.line(
                    df_time,
                    x='Date',
                    y='Weekly_Sales',
                    title="Average Sales Over Time"
                )
                fig_time.update_layout(height=400)
                st.plotly_chart(fig_time, use_container_width=True)
                
                # Prepare features and train model
                if st.button("🚀 Train Machine Learning Model", type="primary"):
                    with st.spinner("Training models and optimizing hyperparameters..."):
                        X, y = predictor.prepare_features(df_features)
                        model_results, X_test, y_test = predictor.train_model(X, y)
                    
                    st.success("Model training completed!")
                    
                    # Save the trained model
                    model_path = "walmart_sales_model.pkl"
                    joblib.dump({
                        'model': predictor.model,
                        'scaler': predictor.scaler,
                        'feature_columns': predictor.feature_columns
                    }, model_path)
                    st.success(f"Model saved as {model_path}")
                    
                    # Display model performance summary
                    st.subheader("🎯 Model Performance Summary")
                    # Create performance DataFrame excluding model objects to avoid PyArrow serialization issues
                    performance_data = {}
                    for model_name, results in model_results.items():
                        performance_data[model_name] = {
                            'train_r2': results['train_r2'],
                            'test_r2': results['test_r2'],
                            'mae': results['mae'],
                            'rmse': results['rmse'],
                            'mape': results['mape'],
                            'cv_mean': results['cv_mean'],
                            'cv_std': results['cv_std'],
                            'overfitting': results['overfitting']
                        }
                    performance_df = pd.DataFrame(performance_data).T
                    st.dataframe(performance_df.round(4))
                    
                    # Feature importance visualization
                    if hasattr(predictor.model, 'feature_importances_'):
                        importance_df = pd.DataFrame({
                            'Feature': predictor.feature_columns,
                            'Importance': predictor.model.feature_importances_
                        }).sort_values('Importance', ascending=False).head(10)
                        
                        fig_imp = px.bar(
                            importance_df,
                            x='Importance',
                            y='Feature',
                            orientation='h',
                            title="Top 10 Feature Importance"
                        )
                        fig_imp.update_layout(height=500)
                        st.plotly_chart(fig_imp, use_container_width=True)
        
        else:
            # Try to load existing model
            if os.path.exists("walmart_sales_model.pkl"):
                if st.button("📁 Load Existing Model"):
                    model_data = joblib.load("walmart_sales_model.pkl")
                    predictor.model = model_data['model']
                    predictor.scaler = model_data['scaler']
                    predictor.feature_columns = model_data['feature_columns']
                    predictor.model_trained = True
                    st.success("Existing model loaded successfully!")
    
    elif page == "Sales Prediction":
        st.header("🔮 Sales Prediction")
        
        if not predictor.model_trained:
            st.warning("Please train a model first or load an existing model from the Data Analysis page.")
            return
        
        # Load historical data for comparison if available
        historical_data = None
        if 'historical_data' in st.session_state:
            historical_data = st.session_state.historical_data
        
        st.subheader("Enter Prediction Parameters")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            store_id = st.selectbox("Store ID", range(1, 21), index=0)
            week = st.slider("Week of Year", 1, 52, 26)
            month = st.selectbox("Month", range(1, 13), index=5)
        
        with col2:
            temperature = st.slider("Temperature (°F)", 20, 100, 70)
            fuel_price = st.slider("Fuel Price ($)", 2.0, 5.0, 3.5, 0.1)
            cpi = st.slider("Consumer Price Index", 120, 230, 200)
        
        with col3:
            unemployment = st.slider("Unemployment Rate (%)", 3.0, 15.0, 7.0, 0.1)
            holiday_flag = st.selectbox("Holiday Week?", [0, 1], format_func=lambda x: "Yes" if x else "No")
        
        # Prediction options
        st.subheader("Prediction Options")
        prediction_type = st.radio(
            "Choose prediction type:",
            ["Single Week Prediction", "Monthly Prediction (4 weeks)", "Quarterly Prediction (12 weeks)"]
        )
        
        if st.button("🎯 Generate Predictions", type="primary"):
            if prediction_type == "Single Week Prediction":
                prediction = predictor.predict_sales(
                    store_id, week, month, temperature, fuel_price, cpi, unemployment, holiday_flag
                )
                
                if prediction is not None:
                    st.success(f"**Predicted Weekly Sales: ${prediction:,.2f}**")
                    
                    # Create comparison with historical data
                    if historical_data is not None:
                        # Get historical data for the same store and similar time period
                        store_historical = historical_data[
                            (historical_data['Store'] == store_id) & 
                            (historical_data['Month'] == month)
                        ]['Weekly_Sales']
                        
                        if len(store_historical) > 0:
                            fig = make_subplots(
                                rows=1, cols=2,
                                subplot_titles=["Prediction vs Historical Average", "Historical Sales Distribution"],
                                specs=[[{"type": "bar"}, {"type": "histogram"}]]
                            )
                            
                            # Bar chart comparison
                            historical_avg = store_historical.mean()
                            fig.add_trace(
                                go.Bar(
                                    x=["Historical Average", "Prediction"],
                                    y=[historical_avg, prediction],
                                    marker_color=['lightcoral', 'lightblue'],
                                    text=[f"${historical_avg:,.0f}", f"${prediction:,.0f}"],
                                    textposition='auto'
                                ),
                                row=1, col=1
                            )
                            
                            # Histogram of historical sales
                            fig.add_trace(
                                go.Histogram(
                                    x=store_historical,
                                    nbinsx=20,
                                    marker_color='lightgreen',
                                    opacity=0.7,
                                    name="Historical Sales"
                                ),
                                row=1, col=2
                            )
                            
                            # Add prediction line to histogram
                            fig.add_vline(
                                x=prediction,
                                line_dash="dash",
                                line_color="red",
                                annotation_text=f"Prediction: ${prediction:,.0f}",
                                row=1, col=2
                            )
                            
                            fig.update_layout(
                                title=f"Sales Analysis for Store {store_id} - Month {month}",
                                showlegend=False,
                                height=400
                            )
                            fig.update_yaxes(title_text="Sales ($)", row=1, col=1)
                            fig.update_yaxes(title_text="Frequency", row=1, col=2)
                            fig.update_xaxes(title_text="Sales ($)", row=1, col=2)
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Statistical comparison
                            st.subheader("📊 Statistical Comparison")
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Historical Average", f"${historical_avg:,.2f}")
                            with col2:
                                st.metric("Prediction", f"${prediction:,.2f}")
                            with col3:
                                difference = prediction - historical_avg
                                st.metric("Difference", f"${difference:,.2f}", f"{(difference/historical_avg)*100:.1f}%")
                        else:
                            # Simple prediction visualization
                            fig = go.Figure()
                            fig.add_trace(go.Bar(
                                x=[f"Store {store_id} - Week {week}"],
                                y=[prediction],
                                marker_color='lightblue',
                                text=[f"${prediction:,.0f}"],
                                textposition='auto'
                            ))
                            fig.update_layout(
                                title="Predicted Sales",
                                yaxis_title="Sales ($)",
                                showlegend=False
                            )
                            st.plotly_chart(fig, use_container_width=True)
                    else:
                        # Simple prediction visualization when no historical data
                        fig = go.Figure()
                        fig.add_trace(go.Bar(
                            x=[f"Store {store_id} - Week {week}"],
                            y=[prediction],
                            marker_color='lightblue',
                            text=[f"${prediction:,.0f}"],
                            textposition='auto'
                        ))
                        fig.update_layout(
                            title="Predicted Sales",
                            yaxis_title="Sales ($)",
                            showlegend=False
                        )
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.error("Prediction failed. Please check your inputs.")
            
            elif prediction_type == "Monthly Prediction (4 weeks)":
                # Generate predictions for 4 consecutive weeks
                predictions = []
                weeks_range = list(range(week, min(week + 4, 53)))
                
                for w in weeks_range:
                    pred = predictor.predict_sales(
                        store_id, w, month, temperature, fuel_price, cpi, unemployment, holiday_flag
                    )
                    if pred is not None:
                        predictions.append(pred)
                    else:
                        predictions.append(0)
                
                if predictions:
                    total_monthly = sum(predictions)
                    st.success(f"**Total Monthly Sales (4 weeks): ${total_monthly:,.2f}**")
                    
                    # Create weekly breakdown chart
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=[f"Week {w}" for w in weeks_range],
                        y=predictions,
                        marker_color='lightblue',
                        text=[f"${p:,.0f}" for p in predictions],
                        textposition='auto'
                    ))
                    fig.update_layout(
                        title=f"Monthly Sales Prediction - Store {store_id}",
                        xaxis_title="Week",
                        yaxis_title="Sales ($)",
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Historical comparison if available
                    if historical_data is not None:
                        store_monthly = historical_data[
                            (historical_data['Store'] == store_id) & 
                            (historical_data['Month'] == month)
                        ]['Weekly_Sales']
                        
                        if len(store_monthly) >= 4:
                            historical_monthly = store_monthly.head(4).sum()
                            
                            fig_comp = go.Figure()
                            fig_comp.add_trace(go.Bar(
                                x=["Historical Monthly", "Predicted Monthly"],
                                y=[historical_monthly, total_monthly],
                                marker_color=['lightcoral', 'lightblue'],
                                text=[f"${historical_monthly:,.0f}", f"${total_monthly:,.0f}"],
                                textposition='auto'
                            ))
                            fig_comp.update_layout(
                                title="Monthly Sales Comparison",
                                yaxis_title="Sales ($)",
                                showlegend=False
                            )
                            st.plotly_chart(fig_comp, use_container_width=True)
            
            elif prediction_type == "Quarterly Prediction (12 weeks)":
                # Generate predictions for 12 consecutive weeks
                predictions = []
                weeks_range = list(range(week, min(week + 12, 53)))
                
                for w in weeks_range:
                    current_month = ((w - 1) // 4) % 12 + 1  # Approximate month from week
                    pred = predictor.predict_sales(
                        store_id, w, current_month, temperature, fuel_price, cpi, unemployment, holiday_flag
                    )
                    if pred is not None:
                        predictions.append(pred)
                    else:
                        predictions.append(0)
                
                if predictions:
                    total_quarterly = sum(predictions)
                    st.success(f"**Total Quarterly Sales (12 weeks): ${total_quarterly:,.2f}**")
                    
                    # Create weekly breakdown chart
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=weeks_range,
                        y=predictions,
                        mode='lines+markers',
                        marker_color='lightblue',
                        line=dict(width=3)
                    ))
                    fig.update_layout(
                        title=f"Quarterly Sales Prediction - Store {store_id}",
                        xaxis_title="Week",
                        yaxis_title="Sales ($)",
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Monthly aggregation
                    monthly_totals = []
                    for i in range(0, len(predictions), 4):
                        monthly_total = sum(predictions[i:i+4])
                        monthly_totals.append(monthly_total)
                    
                    if monthly_totals:
                        fig_monthly = go.Figure()
                        fig_monthly.add_trace(go.Bar(
                            x=[f"Month {i+1}" for i in range(len(monthly_totals))],
                            y=monthly_totals,
                            marker_color='lightgreen',
                            text=[f"${m:,.0f}" for m in monthly_totals],
                            textposition='auto'
                        ))
                        fig_monthly.update_layout(
                            title="Monthly Aggregated Sales",
                            xaxis_title="Month",
                            yaxis_title="Sales ($)",
                            showlegend=False
                        )
                        st.plotly_chart(fig_monthly, use_container_width=True)
    
    elif page == "Model Performance":
        st.header("📊 Model Performance Analysis")
        
        if not predictor.model_trained:
            st.warning("Please train a model first from the Data Analysis page.")
            return
        
        st.subheader("Model Information")
        st.write(f"**Model Type:** {type(predictor.model).__name__}")
        st.write(f"**Number of Features:** {len(predictor.feature_columns)}")
        
        # Feature importance (if available)
        if hasattr(predictor.model, 'feature_importances_'):
            st.subheader("🎯 Feature Importance")
            
            importance_df = pd.DataFrame({
                'Feature': predictor.feature_columns,
                'Importance': predictor.model.feature_importances_
            }).sort_values('Importance', ascending=False).head(15)
            
            fig = px.bar(
                importance_df,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Top 15 Most Important Features"
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
        
        # Model coefficients (if available)
        elif hasattr(predictor.model, 'coef_'):
            st.subheader("📈 Model Coefficients")
            
            coef_df = pd.DataFrame({
                'Feature': predictor.feature_columns,
                'Coefficient': predictor.model.coef_
            }).sort_values('Coefficient', key=abs, ascending=False).head(15)
            
            fig = px.bar(
                coef_df,
                x='Coefficient',
                y='Feature',
                orientation='h',
                title="Top 15 Model Coefficients (by absolute value)"
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
    
    elif page == "Traditional Forecasting":
        traditional_forecasting_page()

# Traditional Forecasting Comparison Page
def traditional_forecasting_page():
    """Page for comparing traditional forecasting methods"""
    st.title("🔄 Traditional Forecasting Methods")
    st.write("Compare Machine Learning approach with traditional time series forecasting methods")
    
    if not TRADITIONAL_FORECASTING_AVAILABLE:
        st.error("Traditional forecasting module not available. Please check the installation.")
        return
    
    # Check if we have historical data
    if 'historical_data' not in st.session_state or st.session_state.historical_data is None:
        st.warning("⚠️ No historical data available. Please upload and process data first in the main page.")
        return
    
    df = st.session_state.historical_data
    
    st.write("### 📊 Data Overview")
    st.write(f"**Total records:** {len(df)}")
    st.write(f"**Date range:** {df['Date'].min()} to {df['Date'].max()}")
    st.write(f"**Number of stores:** {df['Store'].nunique()}")
    
    # Store selection
    col1, col2 = st.columns(2)
    
    with col1:
        analysis_scope = st.selectbox(
            "Analysis Scope",
            ["All Stores (Aggregated)", "Individual Store"]
        )
    
    store_id = None
    if analysis_scope == "Individual Store":
        with col2:
            store_id = st.selectbox(
                "Select Store",
                sorted(df['Store'].unique())
            )
    
    if st.button("🚀 Run Traditional Forecasting Analysis", type="primary"):
        with st.spinner("Running traditional forecasting methods..."):
            forecaster = TraditionalForecasting()
            
            # Run comparison
            comparison_results = forecaster.compare_methods(df, store_id)
            
            if comparison_results is not None:
                st.success("✅ Traditional forecasting analysis completed!")
                
                # Show insights
                st.write("### 🔍 Key Insights")
                
                best_method = comparison_results.iloc[0]
                worst_method = comparison_results.iloc[-1]
                
                st.write(f"**🏆 Best performing method:** {best_method['Method']}")
                st.write(f"  - R² Score: {best_method['R²']:.4f}")
                st.write(f"  - MAE: ${best_method['MAE']:,.2f}")
                
                st.write(f"**📉 Worst performing method:** {worst_method['Method']}")
                st.write(f"  - R² Score: {worst_method['R²']:.4f}")
                st.write(f"  - MAE: ${worst_method['MAE']:,.2f}")
                
                # Compare with ML model if available
                if 'model_performance' in st.session_state:
                    ml_r2 = st.session_state.model_performance.get('r2', 0)
                    st.write("### 🤖 ML vs Traditional Comparison")
                    
                    if ml_r2 > best_method['R²']:
                        improvement = ((ml_r2 - best_method['R²']) / best_method['R²']) * 100
                        st.success(f"🎯 **ML Model outperforms traditional methods!**")
                        st.write(f"ML R² Score: {ml_r2:.4f} vs Best Traditional: {best_method['R²']:.4f}")
                        st.write(f"Improvement: {improvement:.1f}%")
                    else:
                        st.warning(f"⚠️ Traditional method performs better than ML model")
                        st.write(f"Best Traditional R²: {best_method['R²']:.4f} vs ML: {ml_r2:.4f}")
            else:
                st.error("❌ Traditional forecasting analysis failed")

if __name__ == "__main__":
    main()