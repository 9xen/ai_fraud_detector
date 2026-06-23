"""
সমস্ত মডেল ট্রেইন করার স্ক্রিপ্ট
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fraud_detector import FraudDetector
from src.market_predictor import MarketPredictor
from src.generate_data import generate_all

def train_fraud_model():
    """Fraud Detection মডেল ট্রেইন"""
    print("\n" + "="*50)
    print("🔄 Fraud Detection মডেল ট্রেইন শুরু...")
    print("="*50)
    
    detector = FraudDetector()
    df = detector.load_data()
    if df is not None:
        X, y = detector.preprocess(df)
        detector.train(X, y)
        detector.save_model()
        return True
    return False

def train_market_model():
    """Market Prediction মডেল ট্রেইন"""
    print("\n" + "="*50)
    print("🔄 Market Prediction মডেল ট্রেইন শুরু...")
    print("="*50)
    
    predictor = MarketPredictor()
    df = predictor.load_data()
    if df is not None:
        X, y = predictor.preprocess(df)
        predictor.build_model((X.shape[1], X.shape[2]))
        predictor.train(X, y, epochs=30)
        predictor.save_model()
        return True
    return False

def main():
    """সব মডেল ট্রেইন"""
    print("🚀 AI_Finance_Portfolio - মডেল ট্রেইনিং শুরু")
    
    # ডেটা জেনারেট
    generate_all()
    
    # মডেল ট্রেইন
    fraud_success = train_fraud_model()
    market_success = train_market_model()
    
    # ফলাফল
    print("\n" + "="*50)
    print("📊 ট্রেইনিং রেজাল্ট:")
    print(f"✅ Fraud Detection: {'সফল' if fraud_success else 'ব্যর্থ'}")
    print(f"✅ Market Prediction: {'সফল' if market_success else 'ব্যর্থ'}")
    print("="*50)

if __name__ == "__main__":
    main()