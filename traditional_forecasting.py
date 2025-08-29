import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class TraditionalForecasting:
    """Traditional time series forecasting methods for comparison"""
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def prepare_time_series_data(self, df, store_id=None):
        """Prepare data for time series forecasting"""
        if store_id is not None:
            ts_data = df[df['Store'] == store_id].copy()
        else:
            # Aggregate all stores
            ts_data = df.groupby('Date')['Weekly_Sales'].sum().reset_index()
        
        ts_data = ts_data.sort_values('Date')
        ts_data.set_index('Date', inplace=True)
        
        return ts_data
    
    def simple_moving_average(self, ts_data, window=4):
        """Simple Moving Average forecasting"""
        st.write(f"#### 📈 Simple Moving Average (Window: {window})")
        
        # Split data
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data.iloc[:train_size]
        test_data = ts_data.iloc[train_size:]
        
        # Calculate moving average
        ma_forecast = train_data['Weekly_Sales'].rolling(window=window).mean().iloc[-1]
        
        # Create forecast for test period
        forecast = [ma_forecast] * len(test_data)
        
        # Calculate metrics
        mae = mean_absolute_error(test_data['Weekly_Sales'], forecast)
        rmse = np.sqrt(mean_squared_error(test_data['Weekly_Sales'], forecast))
        r2 = r2_score(test_data['Weekly_Sales'], forecast)
        
        results = {
            'method': 'Simple Moving Average',
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'forecast': forecast,
            'actual': test_data['Weekly_Sales'].values
        }
        
        st.write(f"**Metrics:**")
        st.write(f"- MAE: ${mae:,.2f}")
        st.write(f"- RMSE: ${rmse:,.2f}")
        st.write(f"- R²: {r2:.4f}")
        
        return results
    
    def exponential_smoothing(self, ts_data, alpha=0.3):
        """Exponential Smoothing forecasting"""
        st.write(f"#### 📊 Exponential Smoothing (α={alpha})")
        
        # Split data
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data.iloc[:train_size]
        test_data = ts_data.iloc[train_size:]
        
        # Calculate exponential smoothing
        smoothed = [train_data['Weekly_Sales'].iloc[0]]
        for i in range(1, len(train_data)):
            smoothed.append(alpha * train_data['Weekly_Sales'].iloc[i] + (1 - alpha) * smoothed[-1])
        
        # Forecast (use last smoothed value)
        forecast_value = smoothed[-1]
        forecast = [forecast_value] * len(test_data)
        
        # Calculate metrics
        mae = mean_absolute_error(test_data['Weekly_Sales'], forecast)
        rmse = np.sqrt(mean_squared_error(test_data['Weekly_Sales'], forecast))
        r2 = r2_score(test_data['Weekly_Sales'], forecast)
        
        results = {
            'method': 'Exponential Smoothing',
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'forecast': forecast,
            'actual': test_data['Weekly_Sales'].values
        }
        
        st.write(f"**Metrics:**")
        st.write(f"- MAE: ${mae:,.2f}")
        st.write(f"- RMSE: ${rmse:,.2f}")
        st.write(f"- R²: {r2:.4f}")
        
        return results
    
    def seasonal_naive(self, ts_data, season_length=52):
        """Seasonal Naive forecasting"""
        st.write(f"#### 🔄 Seasonal Naive (Season: {season_length} weeks)")
        
        # Split data
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data.iloc[:train_size]
        test_data = ts_data.iloc[train_size:]
        
        # Create seasonal forecast
        forecast = []
        for i in range(len(test_data)):
            # Use value from same season in previous year
            season_idx = (len(train_data) - season_length + i) % len(train_data)
            if season_idx < len(train_data):
                forecast.append(train_data['Weekly_Sales'].iloc[season_idx])
            else:
                forecast.append(train_data['Weekly_Sales'].mean())
        
        # Calculate metrics
        mae = mean_absolute_error(test_data['Weekly_Sales'], forecast)
        rmse = np.sqrt(mean_squared_error(test_data['Weekly_Sales'], forecast))
        r2 = r2_score(test_data['Weekly_Sales'], forecast)
        
        results = {
            'method': 'Seasonal Naive',
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'forecast': forecast,
            'actual': test_data['Weekly_Sales'].values
        }
        
        st.write(f"**Metrics:**")
        st.write(f"- MAE: ${mae:,.2f}")
        st.write(f"- RMSE: ${rmse:,.2f}")
        st.write(f"- R²: {r2:.4f}")
        
        return results
    
    def linear_trend(self, ts_data):
        """Linear Trend forecasting"""
        st.write(f"#### 📈 Linear Trend")
        
        # Split data
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data.iloc[:train_size]
        test_data = ts_data.iloc[train_size:]
        
        # Fit linear trend
        x = np.arange(len(train_data))
        y = train_data['Weekly_Sales'].values
        
        # Simple linear regression
        slope = np.sum((x - np.mean(x)) * (y - np.mean(y))) / np.sum((x - np.mean(x))**2)
        intercept = np.mean(y) - slope * np.mean(x)
        
        # Forecast
        forecast_x = np.arange(len(train_data), len(train_data) + len(test_data))
        forecast = slope * forecast_x + intercept
        
        # Calculate metrics
        mae = mean_absolute_error(test_data['Weekly_Sales'], forecast)
        rmse = np.sqrt(mean_squared_error(test_data['Weekly_Sales'], forecast))
        r2 = r2_score(test_data['Weekly_Sales'], forecast)
        
        results = {
            'method': 'Linear Trend',
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'forecast': forecast,
            'actual': test_data['Weekly_Sales'].values
        }
        
        st.write(f"**Metrics:**")
        st.write(f"- MAE: ${mae:,.2f}")
        st.write(f"- RMSE: ${rmse:,.2f}")
        st.write(f"- R²: {r2:.4f}")
        
        return results
    
    def compare_methods(self, df, store_id=None):
        """Compare all traditional forecasting methods"""
        st.write("### 🔄 Traditional Forecasting Methods Comparison")
        
        # Prepare data
        ts_data = self.prepare_time_series_data(df, store_id)
        
        if len(ts_data) < 10:
            st.error("Not enough data for time series analysis")
            return None
        
        st.write(f"**Data Info:** {len(ts_data)} time periods")
        if store_id:
            st.write(f"**Store:** {store_id}")
        else:
            st.write("**Scope:** All stores aggregated")
        
        # Run all methods
        results = []
        
        try:
            results.append(self.simple_moving_average(ts_data, window=4))
        except Exception as e:
            st.error(f"Moving Average failed: {e}")
        
        try:
            results.append(self.exponential_smoothing(ts_data, alpha=0.3))
        except Exception as e:
            st.error(f"Exponential Smoothing failed: {e}")
        
        try:
            results.append(self.seasonal_naive(ts_data, season_length=min(52, len(ts_data)//2)))
        except Exception as e:
            st.error(f"Seasonal Naive failed: {e}")
        
        try:
            results.append(self.linear_trend(ts_data))
        except Exception as e:
            st.error(f"Linear Trend failed: {e}")
        
        if not results:
            st.error("All forecasting methods failed")
            return None
        
        # Create comparison table
        comparison_df = pd.DataFrame([
            {
                'Method': result['method'],
                'MAE': result['mae'],
                'RMSE': result['rmse'],
                'R²': result['r2']
            }
            for result in results
        ])
        
        # Sort by R² score
        comparison_df = comparison_df.sort_values('R²', ascending=False)
        
        st.write("### 📊 Methods Comparison")
        st.dataframe(comparison_df.round(4))
        
        # Best method
        best_method = comparison_df.iloc[0]
        st.success(f"🏆 **Best Method:** {best_method['Method']} (R² = {best_method['R²']:.4f})")
        
        # Visualization
        if len(results) > 0:
            self.plot_forecasts(ts_data, results)
        
        return comparison_df
    
    def plot_forecasts(self, ts_data, results):
        """Plot all forecasting results"""
        st.write("### 📈 Forecasting Results Visualization")
        
        # Split data for plotting
        train_size = int(len(ts_data) * 0.8)
        train_data = ts_data.iloc[:train_size]
        test_data = ts_data.iloc[train_size:]
        
        fig = go.Figure()
        
        # Plot historical data
        fig.add_trace(go.Scatter(
            x=train_data.index,
            y=train_data['Weekly_Sales'],
            mode='lines',
            name='Historical Data',
            line=dict(color='blue')
        ))
        
        # Plot actual test data
        fig.add_trace(go.Scatter(
            x=test_data.index,
            y=test_data['Weekly_Sales'],
            mode='lines',
            name='Actual (Test)',
            line=dict(color='black', width=3)
        ))
        
        # Plot forecasts
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        for i, result in enumerate(results):
            fig.add_trace(go.Scatter(
                x=test_data.index,
                y=result['forecast'],
                mode='lines',
                name=f"{result['method']} (R²={result['r2']:.3f})",
                line=dict(color=colors[i % len(colors)], dash='dash')
            ))
        
        fig.update_layout(
            title="Traditional Forecasting Methods Comparison",
            xaxis_title="Date",
            yaxis_title="Weekly Sales ($)",
            height=600,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)