"""
FastAPI - AI_Finance_Portfolio API
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
import pandas as pd
import numpy as np
from src.fraud_detector import FraudDetector
from src.market_predictor import MarketPredictor
from src.doc_analyzer import DocAnalyzer

app = FastAPI(
    title="AI Finance Portfolio API",
    description="AI-চালিত ফিন্যান্সিয়াল অ্যানালাইসিস API",
    version="1.0.0"
)

# মডেল লোড
fraud_detector = FraudDetector()
try:
    fraud_detector.load_model()
    print("✅ Fraud Detector লোড হয়েছে")
except:
    print("⚠️ Fraud Detector লোড হয়নি")

market_predictor = MarketPredictor()
try:
    market_predictor.load_model()
    print("✅ Market Predictor লোড হয়েছে")
except:
    print("⚠️ Market Predictor লোড হয়নি")

doc_analyzer = DocAnalyzer()
print("✅ Document Analyzer লোড হয়েছে")

# Request Models
class TransactionInput(BaseModel):
    amount: float
    hour: int
    day_of_week: int
    merchant: str
    location: str

class MarketPredictInput(BaseModel):
    days: int = 30

class DocumentInput(BaseModel):
    text: str

# API Endpoints
@app.get("/")
def read_root():
    return {
        "message": "AI Finance Portfolio API",
        "version": "1.0.0",
        "endpoints": [
            "/predict/fraud",
            "/predict/market",
            "/analyze/document",
            "/health"
        ]
    }

@app.post("/predict/fraud")
def predict_fraud(transaction: TransactionInput):
    """জালিয়াতি সনাক্তকরণ"""
    try:
        # মডেল চেক
        if fraud_detector.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        # ইনপুট প্রিপ্রসেস
        input_data = pd.DataFrame([{
            'amount': transaction.amount,
            'hour': transaction.hour,
            'day_of_week': transaction.day_of_week,
            'merchant': transaction.merchant,
            'location': transaction.location
        }])
        
        # ফিচার তৈরি
        encoded = pd.get_dummies(input_data)
        for col in fraud_detector.features:
            if col not in encoded.columns:
                encoded[col] = 0
        encoded = encoded[fraud_detector.features]
        
        # পূর্বাভাস
        result = fraud_detector.predict(encoded)
        return {
            "status": "success",
            "data": result
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/market")
def predict_market(params: MarketPredictInput):
    """বাজার পূর্বাভাস"""
    try:
        if market_predictor.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        # ডেটা লোড
        df = market_predictor.load_data()
        if df is None:
            raise HTTPException(status_code=404, detail="Market data not found")
        
        X, y = market_predictor.preprocess(df)
        
        # পূর্বাভাস
        last_sequence = X[-1]
        predictions = market_predictor.predict_future(last_sequence, days=params.days)
        
        return {
            "status": "success",
            "days": params.days,
            "predictions": predictions.tolist(),
            "features": market_predictor.features
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/analyze/document")
def analyze_document(doc: DocumentInput):
    """আর্থিক নথি বিশ্লেষণ"""
    try:
        result = doc_analyzer.analyze_financial_document(doc.text)
        return {
            "status": "success",
            "data": result
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health_check():
    """হেলথ চেক"""
    return {
        "status": "healthy",
        "services": {
            "fraud_detector": fraud_detector.model is not None,
            "market_predictor": market_predictor.model is not None,
            "doc_analyzer": True
        }
    }

# রান করার জন্য: uvicorn src.api:app --reload