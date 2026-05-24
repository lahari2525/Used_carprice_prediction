# train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from preprocess import preprocess


df = pd.read_csv('data/car data.csv')


df_clean, encoders = preprocess(df, training=True)


X = df_clean.drop('Selling_Price', axis=1)
y = df_clean['Selling_Price']

# Train/Test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f" MAE  : ₹{mae:,.0f}")
print(f" R²   : {r2:.4f}")
print(f" MAPE : {mape:.2f}%")

import matplotlib.pyplot as plt
feat_imp = pd.Series(model.feature_importances_, index=X.columns)
feat_imp.sort_values().plot(kind='barh', title='Feature Importance')
plt.tight_layout()
plt.savefig('feature_importance.png')

joblib.dump(model, 'model/car_price_model.pkl')
print(" Model saved!")