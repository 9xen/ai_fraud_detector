"""
Fraud Detection Module - লেনদেনের জালিয়াতি সনাক্তকরণ
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetector:
    def __init__(self):
        """FraudDetector ক্লাসের ইনিশিয়ালাইজেশন"""
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.features = None
    
    def load_data(self, filepath='data/transactions.csv'):
        """সিনথেটিক লেনদেন ডেটা লোড"""
        try:
            df = pd.read_csv(filepath)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['month'] = df['timestamp'].dt.month
            print(f"✅ ডেটা লোড হয়েছে: {len(df)} টি লেনদেন")
            return df
        except FileNotFoundError:
            print("❌ ফাইল পাওয়া যায়নি। ডেটা জেনারেট করুন।")
            return None
    
    def preprocess(self, df):
        """ফিচার ইঞ্জিনিয়ারিং ও প্রিপ্রসেসিং"""
        # ডামি ভেরিয়েবল তৈরি
        df_encoded = pd.get_dummies(df, columns=['merchant', 'location'], drop_first=True)
        
        # ফিচার নির্বাচন
        self.features = ['amount', 'hour', 'day_of_week', 'month'] + \
                       [col for col in df_encoded.columns if 'merchant_' in col or 'location_' in col]
        
        X = df_encoded[self.features].values
        y = df_encoded['is_fraud'].values
        
        # স্কেলিং
        X_scaled = self.scaler.fit_transform(X)
        print(f"✅ প্রিপ্রসেসিং সম্পূর্ণ: {X_scaled.shape[1]} টি ফিচার")
        return X_scaled, y
    
    def train(self, X, y):
        """মডেল ট্রেইন"""
        # ট্রেইন-টেস্ট স্প্লিট
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # মডেল ট্রেইন
        self.model.fit(X_train, y_train)
        
        # ইভালুয়েশন
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n📊 মডেল পারফরম্যান্স:")
        print(f"✅ Accuracy: {accuracy:.4f}")
        print(f"\n{classification_report(y_test, y_pred)}")
        
        return self.model
    
    def predict(self, transaction_data):
        """নতুন লেনদেনের জন্য পূর্বাভাস"""
        processed = self.scaler.transform(transaction_data)
        prediction = self.model.predict(processed)
        probability = self.model.predict_proba(processed)
        
        return {
            'is_fraud': bool(prediction[0]),
            'confidence': float(probability[0][1]),
            'risk_score': float(probability[0][1] * 100)
        }
    
    def save_model(self, path='models/fraud_model.pkl'):
        """মডেল সেভ"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'features': self.features
        }, path)
        print(f"✅ মডেল সেভ করা হয়েছে: {path}")
    
    def load_model(self, path='models/fraud_model.pkl'):
        """মডেল লোড"""
        data = joblib.load(path)
        self.model = data['model']
        self.scaler = data['scaler']
        self.features = data['features']
        print(f"✅ মডেল লোড করা হয়েছে: {path}")

# টেস্টিং
if __name__ == "__main__":
    detector = FraudDetector()
    df = detector.load_data()
    if df is not None:
        X, y = detector.preprocess(df)
        detector.train(X, y)
        detector.save_model()