"""
데이터 전처리 유틸리티 모듈
텍스트 임베딩, 오디오 벡터 전처리, 데이터 정규화 등
"""

import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Tuple, Optional, Union
import json
import pickle
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import re
from collections import Counter

class TextPreprocessor:
    """텍스트 전처리 클래스"""
    
    def __init__(self):
        """텍스트 전처리기 초기화"""
        self.stop_words_korean = {
            '이', '그', '저', '것', '들', '에', '의', '를', '을', '가', '이', 
            '은', '는', '과', '와', '로', '으로', '에서', '까지', '부터',
            '하다', '있다', '없다', '되다', '하는', '있는', '없는', '되는'
        }
        
        self.stop_words_english = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did'
        }
    
    def clean_lyrics(self, lyrics: str) -> str:
        """
        가사 텍스트 정리
        
        Args:
            lyrics (str): 원본 가사
            
        Returns:
            str: 정리된 가사
        """
        if not lyrics:
            return ""
        
        # Musixmatch 워터마크 제거
        lyrics = re.sub(r'\*+.*?This.*?Lyrics.*?NOT.*?Commercial.*?use.*?\*+', '', lyrics, flags=re.IGNORECASE)
        
        # 특수 문자 정리 (기본 문장부호 제외)
        lyrics = re.sub(r'[^\w\s가-힣\.,!?\-\'\"()]', ' ', lyrics)
        
        # 여러 공백을 하나로
        lyrics = re.sub(r'\s+', ' ', lyrics)
        
        # 앞뒤 공백 제거
        lyrics = lyrics.strip()
        
        # 너무 짧은 가사 필터링
        if len(lyrics) < 10:
            return ""
        
        return lyrics
    
    def extract_keywords(self, text: str, top_k: int = 10) -> List[str]:
        """
        텍스트에서 키워드 추출
        
        Args:
            text (str): 입력 텍스트
            top_k (int): 추출할 키워드 수
            
        Returns:
            List[str]: 키워드 리스트
        """
        if not text:
            return []
        
        # 텍스트 정리
        text = text.lower()
        words = re.findall(r'\b\w+\b', text)
        
        # 불용어 제거
        filtered_words = []
        for word in words:
            if (len(word) > 2 and 
                word not in self.stop_words_korean and 
                word not in self.stop_words_english):
                filtered_words.append(word)
        
        # 빈도 계산
        word_counts = Counter(filtered_words)
        
        # 상위 키워드 반환
        return [word for word, count in word_counts.most_common(top_k)]
    
    def calculate_text_features(self, text: str) -> Dict[str, float]:
        """
        텍스트의 기본 특징 계산
        
        Args:
            text (str): 입력 텍스트
            
        Returns:
            Dict[str, float]: 텍스트 특징
        """
        if not text:
            return {
                'length': 0, 'word_count': 0, 'sentence_count': 0,
                'avg_word_length': 0, 'korean_ratio': 0, 'english_ratio': 0
            }
        
        # 기본 통계
        length = len(text)
        words = re.findall(r'\b\w+\b', text)
        word_count = len(words)
        sentences = re.split(r'[.!?]+', text)
        sentence_count = len([s for s in sentences if s.strip()])
        
        # 평균 단어 길이
        avg_word_length = sum(len(word) for word in words) / word_count if word_count > 0 else 0
        
        # 언어 비율
        korean_chars = len(re.findall(r'[가-힣]', text))
        english_chars = len(re.findall(r'[a-zA-Z]', text))
        total_chars = korean_chars + english_chars
        
        korean_ratio = korean_chars / total_chars if total_chars > 0 else 0
        english_ratio = english_chars / total_chars if total_chars > 0 else 0
        
        return {
            'length': length,
            'word_count': word_count,
            'sentence_count': sentence_count,
            'avg_word_length': avg_word_length,
            'korean_ratio': korean_ratio,
            'english_ratio': english_ratio
        }

class SentenceBertEmbedder:
    """Sentence-BERT 임베딩 생성 클래스"""
    
    def __init__(self, model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Args:
            model_name (str): 사용할 Sentence-BERT 모델명
        """
        self.model_name = model_name
        self.model = None
        self.embedding_cache = {}
        self.load_model()
    
    def load_model(self):
        """Sentence-BERT 모델 로드"""
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            print(f"Sentence-BERT 모델 로드 완료: {self.model_name}")
        except ImportError:
            print("경고: sentence-transformers가 설치되지 않았습니다.")
            self.model = None
        except Exception as e:
            print(f"Sentence-BERT 모델 로드 실패: {e}")
            self.model = None
    
    def embed_text(self, text: str, use_cache: bool = True) -> np.ndarray:
        """
        텍스트를 벡터로 임베딩
        
        Args:
            text (str): 입력 텍스트
            use_cache (bool): 캐시 사용 여부
            
        Returns:
            np.ndarray: 임베딩 벡터
        """
        if not text or not self.model:
            # 기본 차원 (384)의 제로 벡터 반환
            return np.zeros(384)
        
        # 캐시 확인
        if use_cache and text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            # 임베딩 생성
            embedding = self.model.encode(text, convert_to_numpy=True)
            
            # 캐시 저장
            if use_cache:
                self.embedding_cache[text] = embedding
            
            return embedding
            
        except Exception as e:
            print(f"임베딩 생성 오류: {e}")
            return np.zeros(384)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        배치로 텍스트 임베딩
        
        Args:
            texts (List[str]): 텍스트 리스트
            batch_size (int): 배치 크기
            
        Returns:
            np.ndarray: 임베딩 배열 [num_texts, embedding_dim]
        """
        if not texts or not self.model:
            return np.zeros((len(texts), 384))
        
        try:
            embeddings = self.model.encode(
                texts, 
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=True
            )
            return embeddings
            
        except Exception as e:
            print(f"배치 임베딩 생성 오류: {e}")
            return np.zeros((len(texts), 384))
    
    def save_embeddings(self, embeddings: Dict[str, np.ndarray], 
                       filepath: str = "data/lyrics_embeddings.pkl"):
        """임베딩 캐시 저장"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            with open(filepath, 'wb') as f:
                pickle.dump(embeddings, f)
            print(f"임베딩 저장 완료: {filepath}")
        except Exception as e:
            print(f"임베딩 저장 오류: {e}")
    
    def load_