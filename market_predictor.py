"""
Market Prediction Module - স্টক মার্কেট পূর্বাভাস
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import joblib
import warnings
warnings.filterwarnings('ignore')

# TensorFlow ইম্পোর্ট
try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
except ImportError:
    print("⚠️ TensorFlow ইনস্টল নেই। 'pip install tensorflow' চালান।")

class MarketPredictor:
    def __init__(self, sequence_length=60):
        """MarketPredictor ক্লাসের ইনিশিয়ালাইজেশন"""
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.model = None
        self.features = ['close', 'volume', 'sentiment_score']
    
    def load_data(self, filepath='data/market_data.csv'):
        """মার্কেট ডেটা লোড"""
        try:
            df = pd.read_csv(filepath)
            df['date'] = pd.to_datetime(df['date'])
            print(f"✅ ডেটা লোড হয়েছে: {len(df)} দিনের ডেটা")
            return df
        except FileNotFoundError:
            print("❌ ফাইল পাওয়া যায়নি। ডেটা জেনারেট করুন।")
            return None
    
    def create_sequences(self, data):
        """LSTM-এর জন্য সিকোয়েন্স তৈরি"""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i-self.sequence_length:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def preprocess(self, df):
        """ডেটা প্রিপ্রসেসিং"""
        # ফিচার নির্বাচন
        data = df[self.features].values
        
        # স্কেলিং
        scaled_data = self.scaler.fit_transform(data)
        
        # সিকোয়েন্স তৈরি
        X, y = self.create_sequences(scaled_data)
        print(f"✅ প্রিপ্রসেসিং সম্পূর্ণ: {X.shape[0]} টি সিকোয়েন্স")
        return X, y
    
    def build_model(self, input_shape):
        """LSTM মডেল নির্মাণ"""
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(len(self.features))  # close, volume, sentiment
        ])
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        self.model = model
        print("✅ LSTM মডেল তৈরি করা হয়েছে")
        return model
    
    def train(self, X, y, epochs=50, batch_size=32):
        """মডেল ট্রেইন"""
        # ট্রেইন-টেস্ট স্প্লিট
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Early Stopping
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        
        # ট্রেইন
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=(X_test, y_test),
            callbacks=[early_stop],
            verbose=1
        )
        
        # ইভালুয়েশন
        y_pred = self.model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"\n📊 মডেল পারফরম্যান্স:")
        print(f"✅ MSE: {mse:.6f}")
        print(f"✅ MAE: {mae:.6f}")
        
        return history
    
    def predict_future(self, last_sequence, days=30):
        """ভবিষ্যত পূর্বাভাস"""
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(days):
            pred = self.model.predict(current_sequence.reshape(1, *current_sequence.shape), verbose=0)
            predictions.append(pred[0])
            current_sequence = np.roll(current_sequence, -1, axis=0)
            current_sequence[-1] = pred[0]
        
        # স্কেল রিভার্স
        predictions = self.scaler.inverse_transform(predictions)
        print(f"✅ {days} দিনের পূর্বাভাস তৈরি করা হয়েছে")
        return predictions
    
    def save_model(self, path='models/market_model.h5'):
        """মডেল সেভ"""
        self.model.save(path)
        joblib.dump(self.scaler, 'models/market_scaler.pkl')
        print(f"✅ মডেল সেভ করা হয়েছে: {path}")
    
    def load_model(self, path='models/market_model.h5'):
        """মডেল লোড"""
        try:
            from tensorflow.keras.models import load_model
            self.model = load_model(path)
            self.scaler = joblib.load('models/market_scaler.pkl')
            print(f"✅ মডেল লোড করা হয়েছে: {path}")
        except Exception as e:
            print(f"❌ মডেল লোড করতে সমস্যা: {e}")

# টেস্টিং
if __name__ == "__main__":
    predictor = MarketPredictor()
    df = predictor.load_data()
    if df is not None:
        X, y = predictor.preprocess(df)
        predictor.build_model((X.shape[1], X.shape[2]))
        predictor.train(X, y, epochs=20)
        predictor.save_model()