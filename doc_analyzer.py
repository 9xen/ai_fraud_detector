"""
Document Analysis Module - আর্থিক নথি বিশ্লেষণ
"""

import pandas as pd
import numpy as np
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
except ImportError:
    print("⚠️ Transformers ইনস্টল নেই। 'pip install transformers' চালান।")

try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk
    nltk.download('vader_lexicon', quiet=True)
except:
    print("⚠️ NLTK ইনস্টল নেই।")

class DocAnalyzer:
    def __init__(self):
        """DocAnalyzer ক্লাসের ইনিশিয়ালাইজেশন"""
        # VADER সেন্টিমেন্ট অ্যানালাইজার
        try:
            self.sia = SentimentIntensityAnalyzer()
            print("✅ VADER লোড করা হয়েছে")
        except:
            self.sia = None
        
        # Transformer মডেল
        try:
            self.classifier = pipeline(
                'sentiment-analysis',
                model='distilbert-base-uncased-finetuned-sst-2-english',
                device=-1  # CPU
            )
            print("✅ Transformer মডেল লোড করা হয়েছে")
        except:
            self.classifier = None
        
        # আর্থিক কীওয়ার্ড
        self.financial_keywords = {
            'revenue': ['revenue', 'income', 'earnings', 'sales', 'turnover'],
            'expenses': ['expenses', 'costs', 'spending', 'expenditure', 'overhead'],
            'assets': ['assets', 'property', 'holdings', 'portfolio', 'equity'],
            'liabilities': ['liabilities', 'debt', 'loans', 'obligations', 'payables'],
            'investment': ['investment', 'invest', 'portfolio', 'stocks', 'bonds'],
            'profit': ['profit', 'gain', 'return', 'yield', 'margin'],
            'loss': ['loss', 'deficit', 'decline', 'decrease', 'drop'],
            'growth': ['growth', 'increase', 'rise', 'expansion', 'development']
        }
    
    def analyze_sentiment(self, text):
        """টেক্সট সেন্টিমেন্ট অ্যানালাইসিস"""
        result = {
            'vader': None,
            'transformer': None,
            'overall_sentiment': 'neutral'
        }
        
        # VADER সেন্টিমেন্ট
        if self.sia:
            vader_scores = self.sia.polarity_scores(text)
            result['vader'] = vader_scores
        
        # Transformer মডেল
        if self.classifier:
            try:
                # বড় টেক্সটের জন্য স্প্লিট
                if len(text) > 512:
                    chunks = [text[i:i+512] for i in range(0, len(text), 512)]
                    transformer_results = self.classifier(chunks)
                    avg_score = np.mean([r['score'] for r in transformer_results])
                    avg_label = max(set([r['label'] for r in transformer_results]), 
                                   key=[r['label'] for r in transformer_results].count)
                    result['transformer'] = {
                        'label': avg_label,
                        'score': avg_score
                    }
                else:
                    transformer_result = self.classifier(text)[0]
                    result['transformer'] = transformer_result
            except:
                pass
        
        # ওভারঅল সেন্টিমেন্ট
        if result['vader']:
            compound = result['vader']['compound']
            if compound > 0.05:
                result['overall_sentiment'] = 'positive'
            elif compound < -0.05:
                result['overall_sentiment'] = 'negative'
            else:
                result['overall_sentiment'] = 'neutral'
        
        return result
    
    def extract_financial_entities(self, text):
        """আর্থিক সত্তা নিষ্কাশন"""
        entities = {}
        text_lower = text.lower()
        
        for category, keywords in self.financial_keywords.items():
            count = sum(text_lower.count(keyword) for keyword in keywords)
            if count > 0:
                entities[category] = count
        
        # সংখ্যা ও টাকার পরিমাণ নিষ্কাশন
        money_pattern = r'\$?\d+[\.,]?\d*\s*(million|billion|M|B|k|K|%)?'
        money_matches = re.findall(money_pattern, text)
        if money_matches:
            entities['money_mentions'] = len(money_matches)
        
        return entities
    
    def analyze_financial_document(self, text):
        """সম্পূর্ণ আর্থিক নথি বিশ্লেষণ"""
        # সেন্টিমেন্ট
        sentiment = self.analyze_sentiment(text)
        
        # সত্তা
        entities = self.extract_financial_entities(text)
        
        # পরিসংখ্যান
        words = text.split()
        sentences = [s for s in text.split('.') if s.strip()]
        
        stats = {
            'word_count': len(words),
            'sentence_count': len(sentences),
            'avg_word_length': np.mean([len(word) for word in words]) if words else 0,
            'unique_words': len(set([w.lower() for w in words])),
            'readability_score': self._calculate_readability(text)
        }
        
        # সারাংশ
        summary = self._generate_summary(text, entities, sentiment, stats)
        
        return {
            'sentiment': sentiment,
            'entities': entities,
            'statistics': stats,
            'summary': summary,
            'key_phrases': self._extract_key_phrases(text)
        }
    
    def _calculate_readability(self, text):
        """পাঠযোগ্যতা স্কোর (Flesch Reading Ease)"""
        words = len(text.split())
        sentences = len([s for s in text.split('.') if s.strip()])
        syllables = sum(self._count_syllables(word) for word in text.split())
        
        if sentences == 0 or words == 0:
            return 0
        
        score = 206.835 - 1.015 * (words / sentences) - 84.6 * (syllables / words)
        return max(0, min(100, score))
    
    def _count_syllables(self, word):
        """শব্দের সিলেবল গণনা"""
        word = word.lower()
        count = 0
        vowels = 'aeiouy'
        if word[0] in vowels:
            count += 1
        for index in range(1, len(word)):
            if word[index] in vowels and word[index-1] not in vowels:
                count += 1
        if word.endswith('e'):
            count -= 1
        if count == 0:
            count += 1
        return count
    
    def _extract_key_phrases(self, text):
        """মূল ফ্রেজ নিষ্কাশন"""
        words = text.lower().split()
        stopwords = {'the', 'a', 'an', 'of', 'for', 'on', 'at', 'to', 'in', 'with', 'by'}
        filtered = [w for w in words if w not in stopwords and len(w) > 3]
        word_freq = Counter(filtered)
        return word_freq.most_common(10)
    
    def _generate_summary(self, text, entities, sentiment, stats):
        """সারাংশ তৈরি"""
        summary_parts = [
            f"📄 এই নথিতে মোট {stats['word_count']} টি শব্দ আছে।",
            f"📊 সেন্টিমেন্ট: {sentiment['overall_sentiment']} (score: {sentiment['vader']['compound']:.2f})" if sentiment['vader'] else "",
            f"📈 মূল বিষয়: {', '.join(entities.keys())}" if entities else "কোনো আর্থিক সত্তা পাওয়া যায়নি।",
            f"📖 পাঠযোগ্যতা স্কোর: {stats['readability_score']:.1f}/100"
        ]
        
        summary = " ".join([p for p in summary_parts if p])
        return summary

# টেস্টিং
if __name__ == "__main__":
    analyzer = DocAnalyzer()
    
    sample_text = """
    The company reported strong revenue growth of 15% in Q3, exceeding market expectations. 
    However, operating expenses increased by 8% due to expansion costs. 
    Total assets reached $50M with manageable liabilities of $20M. 
    The investment portfolio performed well with a 12% return on investment.
    """
    
    result = analyzer.analyze_financial_document(sample_text)
    print("\n📊 ডকুমেন্ট অ্যানালাইসিস রেজাল্ট:")
    print(f"Sentiment: {result['sentiment']['overall_sentiment']}")
    print(f"Entities: {result['entities']}")
    print(f"Summary: {result['summary']}")