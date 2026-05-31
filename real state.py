# ============================================
# REAL ESTATE PRICE PREDICTION PROJECT
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')
 
# Set style for better looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("=" * 50)
print("REAL ESTATE PRICE PREDICTION PROJECT")
print("=" * 50)

# ============================================
# 1. LOAD AND EXPLORE DATA
# ============================================
print("\n📊 STEP 1: Loading Data...")
housing = fetch_california_housing()

# Create DataFrame
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['MedHouseVal'] = housing.target  # Target variable (house price in $100,000s)

print(f"✅ Loaded {len(df)} properties")
print(f"✅ Features: {', '.join(housing.feature_names)}")
print(f"\nFirst 5 rows:")
print(df.head())

# Basic statistics
print(f"\n📈 Basic Statistics:")
print(df.describe())

# Check for missing values
print(f"\n🔍 Missing Values:")
print(df.isnull().sum())

# ============================================
# 2. VISUALIZE DATA
# ============================================
print("\n📊 STEP 2: Creating Visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('California Housing Data Analysis', fontsize=16)

# Distribution of house prices
axes[0, 0].hist(df['MedHouseVal'], bins=50, edgecolor='black')
axes[0, 0].set_title('Distribution of House Prices')
axes[0, 0].set_xlabel('Median House Value ($100,000s)')
axes[0, 0].set_ylabel('Frequency')

# Price vs Median Income (most important feature)
axes[0, 1].scatter(df['MedInc'], df['MedHouseVal'], alpha=0.5, s=1)
axes[0, 1].set_title('Price vs Median Income')
axes[0, 1].set_xlabel('Median Income ($100,000s)')
axes[0, 1].set_ylabel('House Price ($100,000s)')

# Price vs House Age
axes[0, 2].scatter(df['HouseAge'], df['MedHouseVal'], alpha=0.5, s=1)
axes[0, 2].set_title('Price vs House Age')
axes[0, 2].set_xlabel('House Age (years)')
axes[0, 2].set_ylabel('House Price ($100,000s)')

# Correlation heatmap
correlation = df.corr()
sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm',
            ax=axes[1, 0], cbar_kws={'label': 'Correlation'})
axes[1, 0].set_title('Feature Correlations')

# Price by location (latitude vs longitude)
scatter = axes[1, 1].scatter(df['Longitude'], df['Latitude'],
                             c=df['MedHouseVal'], cmap='viridis',
                             alpha=0.6, s=1)
axes[1, 1].set_title('House Prices by Location')
axes[1, 1].set_xlabel('Longitude')
axes[1, 1].set_ylabel('Latitude')
plt.colorbar(scatter, ax=axes[1, 1], label='Price ($100,000s)')

# Feature importance preview (correlation with price)
feature_corr = correlation['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
axes[1, 2].barh(feature_corr.index, feature_corr.values)
axes[1, 2].set_title('Correlation with House Price')
axes[1, 2].set_xlabel('Correlation')

plt.tight_layout()
plt.savefig('housing_analysis.png', dpi=100, bbox_inches='tight')
print("✅ Visualizations saved as 'housing_analysis.png'")

# ============================================
# 3. PREPARE DATA FOR MODELING
# ============================================
print("\n🔧 STEP 3: Preparing Data...")

# Split features and target
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

# Split into train and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Scale features (important for some algorithms)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 4. TRAIN MODELS
# ============================================
print("\n🤖 STEP 4: Training Models...")

# Model 1: Linear Regression (simple baseline)
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_predictions = lr_model.predict(X_test_scaled)

# Model 2: Random Forest (more powerful)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)  # Random Forest doesn't need scaled data
rf_predictions = rf_model.predict(X_test)

# ============================================
# 5. EVALUATE MODELS
# ============================================
print("\n📈 STEP 5: Evaluating Models...")

def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"\n{model_name}:")
    print(f"  Mean Absolute Error: ${mae * 100000:,.2f}")
    print(f"  Root Mean Square Error: ${rmse * 100000:,.2f}")
    print(f"  R² Score: {r2:.4f}")

    return mae, rmse, r2

print("Linear Regression:")
lr_mae, lr_rmse, lr_r2 = evaluate_model(y_test, lr_predictions, "Linear Regression")

print("\nRandom Forest:")
rf_mae, rf_rmse, rf_r2 = evaluate_model(y_test, rf_predictions, "Random Forest")

# ============================================
# 6. FEATURE IMPORTANCE
# ============================================
print("\n🔍 STEP 6: Feature Importance Analysis...")

feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nMost Important Features for Price Prediction:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Importance')
plt.title('Random Forest Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png')
print("✅ Feature importance saved as 'feature_importance.png'")

# ============================================
# 7. MAKE PREDICTIONS FOR NEW PROPERTIES
# ============================================
print("\n🏠 STEP 7: Making Predictions for New Properties...")

# Example 1: A typical suburban house
new_house_1 = pd.DataFrame({
    'MedInc': [5.0],        # $50,000 median income
    'HouseAge': [20],       # 20 years old
    'AveRooms': [6],        # 6 rooms on average
    'AveBedrms': [2],       # 2 bedrooms
    'Population': [3000],   # 3000 people in block
    'AveOccup': [3],        # 3 people per household
    'Latitude': [34.5],     # Latitude
    'Longitude': [-118.2]   # Longitude (LA area)
})

# Example 2: A luxury house in expensive area
new_house_2 = pd.DataFrame({
    'MedInc': [12.0],       # $120,000 median income
    'HouseAge': [5],        # 5 years old
    'AveRooms': [8],        # 8 rooms
    'AveBedrms': [4],       # 4 bedrooms
    'Population': [2000],   # 2000 people
    'AveOccup': [2.5],      # 2.5 people per household
    'Latitude': [37.8],     # Latitude (SF area)
    'Longitude': [-122.4]   # Longitude
})

# Example 3: A budget house
new_house_3 = pd.DataFrame({
    'MedInc': [2.5],        # $25,000 median income
    'HouseAge': [50],       # 50 years old
    'AveRooms': [4],        # 4 rooms
    'AveBedrms': [1],       # 1 bedroom
    'Population': [5000],   # 5000 people
    'AveOccup': [4.5],      # 4.5 people per household
    'Latitude': [33.5],     # Latitude
    'Longitude': [-117.5]   # Longitude
})

# Make predictions
price_1 = rf_model.predict(new_house_1)[0] * 100000
price_2 = rf_model.predict(new_house_2)[0] * 100000
price_3 = rf_model.predict(new_house_3)[0] * 100000

print("\nPredicted House Prices:")
print(f"🏡 Typical Suburban House: ${price_1:,.2f}")
print(f"💎 Luxury House: ${price_2:,.2f}")
print(f"💰 Budget House: ${price_3:,.2f}")

# ============================================
# 8. SUMMARY
# ============================================
print("\n" + "=" * 50)
print("PROJECT SUMMARY")
print("=" * 50)
print(f"""
✅ Project Completed Successfully!

What you built:
- A machine learning model that predicts house prices
- Processed {len(df)} real estate properties
- Achieved {rf_r2:.2%} accuracy (R² score)
- Average prediction error: ${rf_mae * 100000:,.2f}

Key Insights:
1. Most important factor: {feature_importance.iloc[0]['feature']}
2. Second most important: {feature_importance.iloc[1]['feature']}
3. Location matters! (latitude/longitude are important)

Next Steps:
1. Try different algorithms (XGBoost, SVM)
2. Add more features (school ratings, crime rates)
3. Use real local data from your area
4. Create a simple web app to show predictions
""")

print("\n🎉 Congratulations! You've built your first Real Estate ML Project!")
