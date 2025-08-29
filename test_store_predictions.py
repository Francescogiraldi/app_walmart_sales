import pandas as pd
import numpy as np
import streamlit as st
from walmart_sales_predictor import WalmartSalesPredictor

def test_store_predictions():
    """Test that different stores predict different sales amounts"""
    print("=== TESTING STORE PREDICTION DIFFERENCES ===")
    
    # Initialize predictor
    predictor = WalmartSalesPredictor()
    
    # Load and prepare data
    try:
        df = pd.read_csv('Walmart_Store_sales.csv')
        print(f"Loaded dataset with {len(df)} rows")
        
        # Clean and prepare data
        df_clean = predictor.load_and_clean_data('Walmart_Store_sales.csv')
        df_engineered = predictor.feature_engineering(df_clean)
        X, y = predictor.prepare_features(df_engineered)
        
        print(f"Prepared features: {X.shape}")
        print(f"Features: {list(X.columns)}")
        
        # Check if Store is in features
        if 'Store' in X.columns:
            print("✅ Store feature is present in the model")
        else:
            print("❌ Store feature is missing - this is the problem!")
            return
        
        # Train model
        print("\nTraining model...")
        predictor.train_model(X, y)
        
        if not predictor.model_trained:
            print("❌ Model training failed")
            return
        
        print("✅ Model trained successfully")
        
        # Test predictions for different stores
        print("\n=== TESTING PREDICTIONS FOR DIFFERENT STORES ===")
        
        # Get unique stores from data
        stores = sorted(df['Store'].dropna().unique())
        test_stores = stores[:5]  # Test first 5 stores
        
        predictions = {}
        
        # Same conditions for all stores
        week = 20
        month = 5
        temperature = 70
        fuel_price = 3.5
        cpi = 200
        unemployment = 7
        holiday_flag = 0
        
        print(f"Testing stores: {test_stores}")
        print(f"Conditions: Week {week}, Month {month}, Temp {temperature}°F")
        print("\nPredictions:")
        
        for store in test_stores:
            try:
                pred = predictor.predict_sales(
                    store_id=store,
                    week=week,
                    month=month,
                    temperature=temperature,
                    fuel_price=fuel_price,
                    cpi=cpi,
                    unemployment=unemployment,
                    holiday_flag=holiday_flag
                )
                predictions[store] = pred
                print(f"  Store {int(store)}: ${pred:,.2f}")
            except Exception as e:
                print(f"  Store {int(store)}: ERROR - {str(e)}")
        
        # Analyze prediction differences
        if len(predictions) > 1:
            pred_values = list(predictions.values())
            min_pred = min(pred_values)
            max_pred = max(pred_values)
            ratio = max_pred / min_pred if min_pred > 0 else float('inf')
            std_dev = np.std(pred_values)
            mean_pred = np.mean(pred_values)
            cv = (std_dev / mean_pred) * 100 if mean_pred > 0 else 0
            
            print(f"\n=== PREDICTION ANALYSIS ===")
            print(f"Min prediction: ${min_pred:,.2f}")
            print(f"Max prediction: ${max_pred:,.2f}")
            print(f"Ratio (max/min): {ratio:.2f}x")
            print(f"Standard deviation: ${std_dev:,.2f}")
            print(f"Coefficient of variation: {cv:.1f}%")
            
            if ratio > 1.5:
                print("✅ SUCCESS: Stores predict significantly different sales amounts!")
                print("✅ Store coefficient is working properly")
            elif ratio > 1.1:
                print("⚠️ PARTIAL: Some difference detected but could be stronger")
            else:
                print("❌ FAILURE: All stores predict very similar sales amounts")
                print("❌ Store coefficient is not working properly")
        else:
            print("❌ Could not test - insufficient predictions")
            
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_store_predictions()