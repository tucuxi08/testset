"""
FastAPI 서버 - 음악 추천 시스템 API
추천 요청 처리, XAI 설명 생성, 재추천 기능 제공
"""

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any
import torch
import json
import os
from datetime import datetime
import uvicorn
import logging

# 내부 모듈 import
from data.user_db import UserDatabase
from model.recommender import MusicRecommenderModel, MusicRecommendationEngine, ModelManager, UserFeatureExtractor
from model.explain import MusicRecommendationExplainer, XAIVisualizer
from server.rerank import RecommendationReranker, AdaptiveRecommender, RecommendationOptimizer
from utils.config import *

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI 앱 생성
app = FastAPI(
    title="Music Recommendation API",
    description="XAI 기반 음악 추천 시스템 API",
    version="1.0.0"
)

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 실제 운영에서는 특정 도메인만 허용
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 보안 설정
security = HTTPBearer()

# Pydantic 모델들 (API 요청/응답 스키마)
class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(..., regex=r'^[^@]+@[^@]+\.[^@]+$')
    password: str = Field(..., min_length=6)
    profile: Optional[Dict] = None

class UserLoginRequest(BaseModel):
    username: str
    password: str

class LikedTrackRequest(BaseModel):
    artist: str
    title: str
    spotify_id: Optional[str] = None
    rating: int = Field(default=5, ge=1, le=5)

class RecommendationRequest(BaseModel):
    seed_artist: str
    seed_title: str
    num_recommendations: int = Field(default=10, ge=1, le=50)
    weights: Optional[Dict[str, float]] = None
    enable_explanation: bool = True
    filters: Optional[Dict] = None

class RecommendationResponse(BaseModel):
    recommendations: List[Dict]
    explanations: Optional[List[Dict]] = None
    user_weights: Dict[str, float]
    total_count: int
    request_info: Dict

class RerankRequest(BaseModel):
    recommendation_id: str
    new_weights: Dict[str, float]
    enable_explanation: bool = True

class FeedbackRequest(BaseModel):
    recommendation_id: str
    feedback_scores: List[float]  # 각 추천 곡에 대한 1-5 점수
    comments: Optional[str] = None

# 전역 변수들 (앱 시작 시 초기화)
user_db = None
recommendation_engine = None
explainer = None
reranker = None
optimizer = None
model = None

# 의존성 함수들
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """JWT 토큰을 통한 사용자 인증 (간단한 구현)"""
    token = credentials.credentials
    
    # 실제 구현에서는 JWT 토큰 검증
    # 여기서는 간단히 토큰을 user_id로 사용
    if not token or len(token) < 10:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="유효하지 않은 토큰",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # 사용자 존재 확인
    user_profile = user_db.get_user_profile(token)
    if not user_profile:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="사용자를 찾을 수 없음",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return token

# 앱 시작 이벤트
@app.on_event("startup")
async def startup_event():
    """앱 시작 시 초기화"""
    global user_db, recommendation_engine, explainer, reranker, optimizer, model
    
    logger.info("음악 추천 API 서버 초기화 중...")
    
    try:
        # 1. 사용자 데이터베이스 초기화
        user_db = UserDatabase()
        logger.info("✓ 사용자 데이터베이스 초기화 완료")
        
        # 2. 모델 로드
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_manager = ModelManager()
        
        if os.path.exists("model/music_recommender.pth"):
            model, config = model_manager.load_model(device)
            logger.info("✓ 학습된 모델 로드 완료")
        else:
            # 모델이 없으면 기본 설정으로 생성
            config = {
                'user_embedding_dim': 64,
                'lyrics_embedding_dim': 384,
                'audio_feature_dim': 13,
                'hidden_dims': [256, 128, 64],
                'dropout_rate': 0.3,
                'num_genres': 20
            }
            model = MusicRecommenderModel(config)
            model.to(device)
            logger.warning("⚠ 학습된 모델을 찾을 수 없어 기본 모델로 초기화")
        
        # 3. 추천 엔진 초기화
        user_extractor = UserFeatureExtractor()
        
        try:
            from sentence_transformers import SentenceTransformer
            lyrics_embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            logger.info("✓ Sentence-BERT 모델 로드 완료")
        except ImportError:
            lyrics_embedder = None
            logger.warning("⚠ sentence-transformers가 설치되지 않음")
        
        recommendation_engine = MusicRecommendationEngine(model, user_extractor, lyrics_embedder)
        logger.info("✓ 추천 엔진 초기화 완료")
        
        # 4. XAI 설명기 초기화
        explainer = MusicRecommendationExplainer(model, device, user_extractor)
        logger.info("✓ XAI 설명기 초기화 완료")
        
        # 5. 재추천 시스템 초기화
        reranker = RecommendationReranker()
        optimizer = RecommendationOptimizer()
        logger.info("✓ 재추천 시스템 초기화 완료")
        
        logger.info("🚀 API 서버 초기화 완료!")
        
    except Exception as e:
        logger.error(f"❌ 초기화 중 오류 발생: {e}")
        raise

# API 엔드포인트들

@app.get("/")
async def root():
    """API 상태 확인"""
    return {
        "message": "Music Recommendation API",
        "version": "1.0.0",
        "status": "running",
        "timestamp": datetime.now().isoformat()
    }

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
async def register_user(request: UserRegisterRequest):
    """사용자 회원가입"""
    try:
        success, result = user_db.create_user(
            username=request.username,
            email=request.email,
            password=request.password,
            profile_data=request.profile
        )
        
        if success:
            return {
                "message": "회원가입 성공",
                "user_id": result,
                "username": request.username
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=result
            )
            
    except Exception as e:
        logger.error(f"회원가입 오류: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="회원가입 처리 중 오류 발생"
        )

@app.post("/auth/login")
async def login_user(request: UserLoginRequest):
    """사용자 로그인"""
    try:
        success, user_id = user_db.authenticate_user(
            username=request.username,
            password=request.password
        )
        
        if success:
            # 실제 구현에서는 JWT 토큰 생성
            # 여기서는 간단히 user_id를 토큰으로 사용
            return {
                "message": "로그인 성공",
                "access_token": user_id,
                "token_type": "bearer",
                "user_id": user_id
            }
        else:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="잘못된 사용자명 또는 비밀번호"
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"로그인 오류: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="로그인 처리 중 오류 발생"
        )

@app.get("/user/profile")
async def get_user_profile(user_id: str = Depends(get_current_user)):
    """사용자 프로필 조회"""
    try:
        profile = user_db.get_user_profile(user_id)
        if not profile:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="사용자 프로필을 찾을 수 없음"
            )
        
        return profile
        
    