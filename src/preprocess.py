
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib

def preprocess(df, training=True, encoders=None):
    df = df.copy()
    
    
    # Car age is more meaningful than raw year
    df['Car_Age'] = 2024 - df['Year']
    df.drop('Year', axis=1, inplace=True)


    if 'Car_Name' in df.columns:
        df.drop('Car_Name', axis=1, inplace=True)

    df.dropna(inplace=True)

 
    cat_cols = ['Fuel_Type', 'Seller_Type', 'Transmission', 'Owner']
    
    if training:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le
        joblib.dump(encoders, 'model/encoders.pkl')
    else:
        for col in cat_cols:
            df[col] = encoders[col].transform(df[col])
    
    return df, encoders