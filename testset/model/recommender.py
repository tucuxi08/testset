"""
딥러닝 기반 음악 추천 모델 정의 (PyTorch)
사용자 정보 + 가사 임베딩 + 오디오 특징을 결합하여 추천 점수 생성
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import json

class MusicRecommenderModel(nn.Module):
    def __init__(self, config: Dict):
        """
        음악 추천 딥러닝 모델
        
        Args:
            config (Dict): 모델 설정 정보
                - user_embedding_dim: 사용자 임베딩 차원
                - lyrics_embedding_dim: 가사 임베딩 차원 (Sentence-BERT 출력)
                - audio_feature_dim: 오디오 특징 차원
                - hidden_dims: 히든 레이어 차원들
                - dropout_rate: 드롭아웃 비율
                - num_genres: 장르 수 (원핫 인코딩용)
        """
        super(MusicRecommenderModel, self).__init__()
        
        self.config = config
        
        # 입력 차원 설정
        self.user_embedding_dim = config.get('user_embedding_dim', 64)
        self.lyrics_embedding_dim = config.get('lyrics_embedding_dim', 384)  # Sentence-BERT 기본 차원
        self.audio_feature_dim = config.get('audio_feature_dim', 13)  # Spotify audio features 수
        self.num_genres = config.get('num_genres', 20)
        
        # 히든 레이어 차원
        self.hidden_dims = config.get('hidden_dims', [256, 128, 64])
        self.dropout_rate = config.get('dropout_rate', 0.3)
        
        # 사용자 특징 처리 레이어
        # 사용자의 좋아요 곡 기반 임베딩 + 프로필 정보
        self.user_profile_dim = 10  # age_group, time_pref, activity_pref 등
        user_input_dim = self.user_embedding_dim + self.num_genres + self.user_profile_dim
        
        self.user_encoder = nn.Sequential(
            nn.Linear(user_input_dim, self.hidden_dims[0] // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dims[0] // 2, self.hidden_dims[0] // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate)
        )
        
        # 가사 특징 처리 레이어
        self.lyrics_encoder = nn.Sequential(
            nn.Linear(self.lyrics_embedding_dim, self.hidden_dims[0] // 2),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dims[0] // 2, self.hidden_dims[0] // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate)
        )
        
        # 오디오 특징 처리 레이어
        self.audio_encoder = nn.Sequential(
            nn.Linear(self.audio_feature_dim, self.hidden_dims[0] // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate),
            nn.Linear(self.hidden_dims[0] // 4, self.hidden_dims[0] // 4),
            nn.ReLU(),
            nn.Dropout(self.dropout_rate)
        )
        
        # 결합된 특징 처리를 위한 MLP
        combined_input_dim = (self.hidden_dims[0] // 4) * 3  # user + lyrics + audio
        
        mlp_layers = []
        input_dim = combined_input_dim
        
        for hidden_dim in self.hidden_dims:
            mlp_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout_rate)
            ])
            input_dim = hidden_dim
        
        # 최종 추천 점수 출력 레이어
        mlp_layers.append(nn.Linear(input_dim, 1))
        mlp_layers.append(nn.Sigmoid())  # 0-1 사이의 추천 점수
        
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 가중치 초기화
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """가중치 초기화"""
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
    
    def forward(self, user_features: torch.Tensor, lyrics_embedding: torch.Tensor, 
                audio_features: torch.Tensor, return_embeddings: bool = False) -> torch.Tensor:
        """
        순전파
        
        Args:
            user_features (torch.Tensor): 사용자 특징 [batch_size, user_feature_dim]
            lyrics_embedding (torch.Tensor): 가사 임베딩 [batch_size, lyrics_embedding_dim]
            audio_features (torch.Tensor): 오디오 특징 [batch_size, audio_feature_dim]
            return_embeddings (bool): 중간 임베딩도 반환할지 여부 (XAI용)
            
        Returns:
            torch.Tensor: 추천 점수 [batch_size, 1] 또는 (점수, 임베딩들) 튜플
        """
        # 각 모달리티별 인코딩
        user_encoded = self.user_encoder(user_features)  # [batch_size, hidden_dim//4]
        lyrics_encoded = self.lyrics_encoder(lyrics_embedding)  # [batch_size, hidden_dim//4]
        audio_encoded = self.audio_encoder(audio_features)  # [batch_size, hidden_dim//4]
        
        # 특징 결합
        combined_features = torch.cat([user_encoded, lyrics_encoded, audio_encoded], dim=1)
        
        # MLP를 통한 최종 추천 점수 계산
        recommendation_score = self.mlp(combined_features)
        
        if return_embeddings:
            embeddings = {
                'user_encoded': user_encoded,
                'lyrics_encoded': lyrics_encode