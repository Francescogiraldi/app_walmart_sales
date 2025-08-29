import pandas as pd
import numpy as np
from walmart_sales_predictor import WalmartSalesPredictor
import matplotlib.pyplot as plt
import seaborn as sns

def debug_feature_importance():
    """Debug script to analyze feature importance and coefficients"""
    print("🔍 DEBUGGING FEATURE IMPORTANCE AND COEFFICIENTS")
    print("=" * 60)
    
    # Initialize predictor
    predictor = WalmartSalesPredictor()
    
    # Load data
    try:
        df = predictor.load_and_clean_data('Walmart.csv')
        print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # Check Store column values
    print("\n📊 STORE COLUMN ANALYSIS:")
    print(f"- Unique stores: {df['Store'].nunique()}")
    print(f"- Store range: {df['Store'].min()} to {df['Store'].max()}")
    print(f"- Store data type: {df['Store'].dtype}")
    print(f"- Sample Store values: {df['Store'].head(10).tolist()}")
    
    # Analyze Store vs Sales relationship
    store_sales = df.groupby('Store')['Weekly_Sales'].agg(['mean', 'std', 'count']).round(2)
    print(f"\n📈 STORE-SALES RELATIONSHIP:")
    print(f"- Best performing store: {store_sales['mean'].idxmax()} (${store_sales['mean'].max():,.2f})")
    print(f"- Worst performing store: {store_sales['mean'].idxmin()} (${store_sales['mean'].min():,.2f})")
    print(f"- Performance ratio: {store_sales['mean'].max() / store_sales['mean'].min():.2f}x")
    
    # Feature engineering
    df_features = predictor.feature_engineering(df)
    print(f"\n🔧 After feature engineering: {df_features.shape[1]} columns")
    
    # Prepare features
    X, y = predictor.prepare_features(df_features)
    print(f"\n🎯 Final features: {X.shape[1]} columns")
    print(f"- Feature columns: {list(X.columns)}")
    
    # Check if Store is in final features
    if 'Store' in X.columns:
        print("\n✅ Store feature found in final dataset")
        print(f"- Store values range: {X['Store'].min()} to {X['Store'].max()}")
        print(f"- Store unique values: {X['Store'].nunique()}")
        print(f"- Store data type: {X['Store'].dtype}")
        
        # Analyze Store feature correlation with target
        store_target_corr = X['Store'].corr(y)
        print(f"- Store-Sales correlation: {store_target_corr:.4f}")
        
        if abs(store_target_corr) < 0.1:
            print("⚠️ WARNING: Very weak correlation between Store and Sales!")
            print("This explains why Store has low importance.")
            
            # Investigate why correlation is weak
            print("\n🔍 INVESTIGATING WEAK CORRELATION:")
            
            # Check if Store values were transformed incorrectly
            original_stores = df['Store'].unique()
            final_stores = X['Store'].unique()
            print(f"- Original unique stores: {len(original_stores)}")
            print(f"- Final unique stores: {len(final_stores)}")
            
            if len(original_stores) != len(final_stores):
                print("❌ Store values were modified during preprocessing!")
            
            # Check Store value distribution
            print(f"\n📊 Store value distribution in final dataset:")
            store_dist = X['Store'].value_counts().head(10)
            for store, count in store_dist.items():
                print(f"  Store {store}: {count} occurrences")
                
    else:
        print("\n❌ Store feature NOT found in final dataset!")
        print("This is the root cause of the problem.")
        return
    
    # Train a simple model to check feature importance
    print("\n🤖 TRAINING MODEL FOR FEATURE IMPORTANCE ANALYSIS:")
    
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Get feature importance
    feature_importance = dict(zip(X.columns, rf_model.feature_importances_))
    sorted_importance = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
    
    print("\n📊 TOP 15 FEATURE IMPORTANCE:")
    for i, (feature, importance) in enumerate(list(sorted_importance.items())[:15], 1):
        emoji = "🏪" if feature == "Store" else "📊"
        print(f"  {i:2d}. {emoji} {feature:<25}: {importance:.6f}")
    
    # Find Store rank
    store_rank = list(sorted_importance.keys()).index('Store') + 1 if 'Store' in sorted_importance else len(sorted_importance)
    store_importance = feature_importance.get('Store', 0)
    
    print(f"\n🏪 STORE FEATURE ANALYSIS:")
    print(f"- Store importance: {store_importance:.6f}")
    print(f"- Store rank: #{store_rank} out of {len(X.columns)} features")
    
    if store_rank > 10:
        print("❌ Store importance is too low!")
        print("\n🔍 POSSIBLE CAUSES:")
        print("1. Store values were incorrectly encoded/transformed")
        print("2. Other features are dominating the model")
        print("3. Store-Sales relationship is not linear")
        print("4. Feature engineering created features that overshadow Store")
        
        # Analyze top features to see what's dominating
        print("\n📈 TOP 5 DOMINATING FEATURES:")
        for i, (feature, importance) in enumerate(list(sorted_importance.items())[:5], 1):
            print(f"  {i}. {feature}: {importance:.6f} ({importance/store_importance:.1f}x more important than Store)")
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    top_15_features = list(sorted_importance.keys())[:15]
    top_15_importance = [sorted_importance[f] for f in top_15_features]
    
    colors = ['red' if f == 'Store' else 'skyblue' for f in top_15_features]
    
    plt.barh(range(len(top_15_features)), top_15_importance, color=colors)
    plt.yticks(range(len(top_15_features)), top_15_features)
    plt.xlabel('Feature Importance')
    plt.title('Top 15 Feature Importance (Store highlighted in red)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_debug.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n💾 Visualization saved as 'feature_importance_debug.png'")
    print("\n✅ Debug analysis complete!")

if __name__ == "__main__":
    debug_feature_importance()