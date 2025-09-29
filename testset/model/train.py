"""
음악 추천 모델 학습 스크립트
사용자-곡 상호작용 데이터를 기반으로 딥러닝 모델 학습
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from tqdm import tqdm
import random

from model.recommender import MusicRecommenderModel, UserFeatureExtractor, AudioFeatureProcessor, ModelManager

class MusicRecommendationDataset(Dataset):
    """음악 추천 학습용 데이터셋"""
    
    def __init__(self, interactions: List[Dict], user_profiles: Dict, 
                 audio_features_data: Dict, lyrics_embeddings: Dict,
                 user_feature_extractor: UserFeatureExtractor,
                 negative_sampling_ratio: int = 4):
        """
        Args:
            interactions: 사용자-곡 상호작용 데이터 (좋아요, 평점 등)
            user_profiles: 사용자 프로필 정보
            audio_features_data: 오디오 특징 데이터
            lyrics_embeddings: 가사 임베딩 데이터
            user_feature_extractor: 사용자 특징 추출기
            negative_sampling_ratio: 부정 샘플링 비율
        """
        self.interactions = interactions
        self.user_profiles = user_profiles
        self.audio_features_data = audio_features_data
        self.lyrics_embeddings = lyrics_embeddings
        self.user_extractor = user_feature_extractor
        self.negative_sampling_ratio = negative_sampling_ratio
        
        # 학습용 샘플 생성
        self.samples = self._create_training_samples()
        
        print(f"학습 샘플 수: {len(self.samples)}")
        positive_samples = sum(1 for s in self.samples if s['label'] == 1)
        print(f"긍정 샘플: {positive_samples}, 부정 샘플: {len(self.samples) - positive_samples}")
    
    def _create_training_samples(self) -> List[Dict]:
        """긍정/부정 샘플을 포함한 학습 데이터 생성"""
        samples = []
        
        # 모든 곡 리스트 생성 (부정 샘플링용)
        all_songs = set()
        for interaction in self.interactions:
            song_key = f"{interaction['artist']}_{interaction['title']}".replace(" ", "_")
            all_songs.add(song_key)
        all_songs = list(all_songs)
        
        # 사용자별 상호작용 그룹화
        user_interactions = {}
        for interaction in self.interactions:
            user_id = interaction['user_id']
            if user_id not in user_interactions:
                user_interactions[user_id] = []
            user_interactions[user_id].append(interaction)
        
        for user_id, user_tracks in user_interactions.items():
            # 사용자 프로필 확인
            if user_id not in self.user_profiles:
                continue
                
            # 사용자가 좋아한 곡들
            liked_songs = set()
            
            for interaction in user_tracks:
                song_key = f"{interaction['artist']}_{interaction['title']}".replace(" ", "_")
                
                # 필요한 데이터가 모두 있는지 확인
                if (song_key not in self.audio_features_data or 
                    song_key not in self.lyrics_embeddings):
                    continue
                
                liked_songs.add(song_key)
                
                # 긍정 샘플 추가
                label = 1.0 if interaction.get('rating', 3) >= 3 else 0.0
                samples.append({
                    'user_id': user_id,
                    'song_key': song_key,
                    'artist': interaction['artist'],
                    'title': interaction['title'],
                    'label': label
                })
            
            # 부정 샘플링 (사용자가 상호작용하지 않은 곡들)
            available_negative_songs = [song for song in all_songs if song not in liked_songs]
            
            if available_negative_songs:
                num_negative = min(
                    len(liked_songs) * self.negative_sampling_ratio,
                    len(available_negative_songs)
                )
                
                negative_songs = random.sample(available_negative_songs, num_negative)
                
                for song_key in negative_songs:
                    # 곡 정보 추출
                    artist, title = song_key.replace("_", " ").split("_", 1)
                    
                    samples.append({
                        'user_id': user_id,
                        'song_key': song_key,
                        'artist': artist,
                        'title': title,
                        'label': 0.0  # 부정 샘플
                    })
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # 사용자 특징 추출
        user_profile = self.user_profiles[sample['user_id']]
        liked_tracks = user_profile.get('liked_tracks', [])
        
        user_features = self.user_extractor.extract_user_features(
            user_profile, liked_tracks, self.audio_features_data
        )
        
        # 가사 임베딩
        lyrics_embedding = torch.tensor(
            self.lyrics_embeddings[sample['song_key']], 
            dtype=torch.float32
        )
        
        # 오디오 특징
        audio_features = AudioFeatureProcessor.normalize_audio_features(
            self.audio_features_data[sample['song_key']]
        )
        
        # 레이블
        label = torch.tensor(sample['label'], dtype=torch.float32)
        
        return {
            'user_features': user_features,
            'lyrics_embedding': lyrics_embedding,
            'audio_features': audio_features,
            'label': label,
            'user_id': sample['user_id'],
            'song_key': sample['song_key']
        }

class MusicRecommenderTrainer:
    """음악 추천 모델 학습 관리 클래스"""
    
    def __init__(self, model: MusicRecommenderModel, device: torch.device):
        """
        Args:
            model: 학습할 모델
            device: 학습에 사용할 디바이스
        """
        self.model = model.to(device)
        self.device = device
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': []
        }
    
    def train_epoch(self, dataloader: DataLoader, optimizer: torch.optim.Optimizer,
                   criterion: nn.Module) -> Tuple[float, float]:
        """한 에포크 학습"""
        self.model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        for batch in tqdm(dataloader, desc="Training"):
            # 데이터를 디바이스로 이동
            user_features = batch['user_features'].to(self.device)
            lyrics_embedding = batch['lyrics_embedding'].to(self.device)
            audio_features = batch['audio_features'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # 그래디언트 초기화
            optimizer.zero_grad()
            
            # 순전파
            predictions = self.model(user_features, lyrics_embedding, audio_features)
            predictions = predictions.squeeze()
            
            # 손실 계산
            loss = criterion(predictions, labels)
            
            # 역전파
            loss.backward()
            optimizer.step()
            
            # 통계 업데이트
            total_loss += loss.item()
            
            # 정확도 계산 (0.5 임계값 사용)
            predicted_labels = (predictions > 0.5).float()
            correct_predictions += (predicted_labels == labels).sum().item()
            total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def validate_epoch(self, dataloader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        """검증"""
        self.model.eval()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation"):
                # 데이터를 디바이스로 이동
                user_features = batch['user_features'].to(self.device)
                lyrics_embedding = batch['lyrics_embedding'].to(self.device)
                audio_features = batch['audio_features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # 순전파
                predictions = self.model(user_features, lyrics_embedding, audio_features)
                predictions = predictions.squeeze()
                
                # 손실 계산
                loss = criterion(predictions, labels)
                
                # 통계 업데이트
                total_loss += loss.item()
                
                # 정확도 계산
                predicted_labels = (predictions > 0.5).float()
                correct_predictions += (predicted_labels == labels).sum().item()
                total_predictions += labels.size(0)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct_predictions / total_predictions
        
        return avg_loss, accuracy
    
    def train(self, train_dataloader: DataLoader, val_dataloader: DataLoader,
              num_epochs: int, learning_rate: float = 1e-3,
              weight_decay: float = 1e-4, save_path: str = "model/music_recommender.pth"):
        """전체 학습 과정"""
        
        # 옵티마이저 및 손실함수 설정
        optimizer = optim.Adam(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        
        # 이진 분류를 위한 손실함수
        criterion = nn.BCELoss()
        
        # 학습률 스케줄러
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        best_val_loss = float('inf')
        early_stopping_counter = 0
        early_stopping_patience = 10
        
        print(f"학습 시작 - 에포크: {num_epochs}, 학습률: {learning_rate}")
        print(f"디바이스: {self.device}")
        print("-" * 70)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # 학습
            train_loss, train_acc = self.train_epoch(train_dataloader, optimizer, criterion)
            
            # 검증
            val_loss, val_acc = self.validate_epoch(val_dataloader, criterion)
            
            # 학습률 스케줄링
            scheduler.step(val_loss)
            
            # 이력 저장
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_accuracy'].append(train_acc)
            self.history['val_accuracy'].append(val_acc)
            
            # 결과 출력
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
            
            # 최고 성능 모델 저장
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stopping_counter = 0
                
                # 모델 저장
                model_manager = ModelManager(save_path)
                model_manager.save_model(
                    self.model, 
                    self.model.config,
                    optimizer.state_dict(),
                    epoch,
                    val_loss
                )
                print(f"✓ 최고 성능 모델 저장 (Val Loss: {val_loss:.4f})")
            else:
                early_stopping_counter += 1
            
            # 조기 종료
            if early_stopping_counter >= early_stopping_patience:
                print(f"\n조기 종료 - {early_stopping_patience} 에포크 동안 성능 향상 없음")
                break
        
        print(f"\n학습 완료!")
        print(f"최고 검증 손실: {best_val_loss:.4f}")
        
        return self.history
    
    def plot_training_history(self, save_path: str = "model/training_history.png"):
        """학습 이력 시각화"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 손실 그래프
        ax1.plot(self.history['train_loss'], label='Train Loss', color='blue')
        ax1.plot(self.history['val_loss'], label='Validation Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 정확도 그래프
        ax2.plot(self.history['train_accuracy'], label='Train Accuracy', color='blue')
        ax2.plot(self.history['val_accuracy'], label='Validation Accuracy', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"학습 이력 그래프가 {save_path}에 저장되었습니다.")
        plt.show()

def load_training_data() -> Tuple[List[Dict], Dict, Dict, Dict]:
    """학습 데이터 로드"""
    print("학습 데이터 로딩 중...")
    
    # 1. 사용자-곡 상호작용 데이터 (좋아요 곡들을 긍정 샘플로 사용)
    from data.user_db import UserDatabase
    user_db = UserDatabase()
    
    # 모든 사용자의 좋아요 곡을 상호작용 데이터로 변환
    interactions = []
    user_profiles = {}
    
    # 실제 구현에서는 DB에서 모든 사용자 조회
    # 여기서는 테스트용 데이터 생성
    test_user_ids = ["test_user_1", "test_user_2", "test_user_3"]
    
    for user_id in test_user_ids:
        profile = user_db.get_user_profile(user_id)
        if profile:
            liked_tracks = user_db.get_user_liked_tracks(user_id)
            user_profiles[user_id] = {**profile, 'liked_tracks': liked_tracks}
            
            # 좋아요 곡들을 긍정 상호작용으로 변환
            for track in liked_tracks:
                interactions.append({
                    'user_id': user_id,
                    'artist': track['artist'],
                    'title': track['title'],
                    'rating': track.get('rating', 5),
                    'interaction_type': 'like'
                })
    
    # 2. 오디오 특징 데이터 로드
    with open('data/audio_features_data.json', 'r', encoding='utf-8') as f:
        audio_data_list = json.load(f)
    
    audio_features_data = {}
    for item in audio_data_list:
        song_key = f"{item['artist']}_{item['title']}".replace(" ", "_")
        audio_features_data[song_key] = item
    
    # 3. 가사 임베딩 데이터 생성 (실제로는 미리 계산된 임베딩 로드)
    lyrics_embeddings = {}
    
    # Sentence-BERT로 가사 임베딩 생성
    try:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        
        with open('data/lyrics_data.json', 'r', encoding='utf-8') as f:
            lyrics_data = json.load(f)
        
        for item in lyrics_data:
            song_key = f"{item['artist']}_{item['title']}".replace(" ", "_")
            if item['lyrics']:
                # 가사에서 Musixmatch 워터마크 제거
                lyrics_clean = item['lyrics'].replace("****** This Lyrics is NOT for Commercial use *******", "").strip()
                embedding = embedder.encode(lyrics_clean)
                lyrics_embeddings[song_key] = embedding.tolist()
    except ImportError:
        print("sentence-transformers가 설치되지 않음. 랜덤 임베딩 사용")
        # 랜덤 임베딩으로 대체
        for song_key in audio_features_data.keys():
            lyrics_embeddings[song_key] = np.random.randn(384).tolist()
    
    print(f"상호작용 데이터: {len(interactions)}개")
    print(f"사용자 프로필: {len(user_profiles)}개")
    print(f"오디오 특징: {len(audio_features_data)}개")
    print(f"가사 임베딩: {len(lyrics_embeddings)}개")
    
    return interactions, user_profiles, audio_features_data, lyrics_embeddings

def create_synthetic_training_data(num_users: int = 100, num_songs: int = 1000) -> Tuple[List[Dict], Dict, Dict, Dict]:
    """합성 학습 데이터 생성 (실제 데이터가 없을 때 사용)"""
    print(f"합성 데이터 생성 중... (사용자: {num_users}, 곡: {num_songs})")
    
    # 장르 리스트
    genres = ['pop', 'rock', 'hip-hop', 'r&b', 'electronic', 'k-pop', 'jazz', 'classical']
    artists = ['Artist_' + str(i) for i in range(num_songs // 10)]
    
    # 1. 합성 곡 데이터 생성
    audio_features_data = {}
    lyrics_embeddings = {}
    
    for i in range(num_songs):
        artist = random.choice(artists)
        title = f"Song_{i}"
        song_key = f"{artist}_{title}"
        
        # 오디오 특징 (0-1 범위의 랜덤값)
        audio_features_data[song_key] = {
            'artist': artist,
            'title': title,
            'danceability': random.random(),
            'energy': random.random(),
            'key': random.randint(0, 11),
            'loudness': random.uniform(-60, 0),
            'mode': random.randint(0, 1),
            'speechiness': random.random(),
            'acousticness': random.random(),
            'instrumentalness': random.random(),
            'liveness': random.random(),
            'valence': random.random(),
            'tempo': random.uniform(60, 200),
            'duration_ms': random.randint(120000, 300000),
            'time_signature': random.randint(3, 7)
        }
        
        # 가사 임베딩 (랜덤)
        lyrics_embeddings[song_key] = np.random.randn(384).tolist()
    
    # 2. 합성 사용자 프로필 생성
    user_profiles = {}
    interactions = []
    
    for i in range(num_users):
        user_id = f"user_{i}"
        
        # 사용자 프로필
        user_profiles[user_id] = {
            'user_id': user_id,
            'username': f"user_{i}",
            'age_group': random.choice(['10-19', '20-29', '30-39', '40-49', '50+']),
            'preferred_genres': random.sample(genres, random.randint(1, 3)),
            'preferred_languages': random.choice([['Korean'], ['English'], ['Korean', 'English']]),
            'listening_time_preference': random.choice(['morning', 'afternoon', 'evening', 'night']),
            'activity_preference': random.choice(['workout', 'study', 'relax', 'party']),
            'liked_tracks': []
        }
        
        # 사용자별 좋아요 곡 생성 (선호도에 따라)
        user_song_keys = list(audio_features_data.keys())
        num_liked = random.randint(5, 20)
        liked_songs = random.sample(user_song_keys, num_liked)
        
        for song_key in liked_songs:
            audio_data = audio_features_data[song_key]
            artist, title = audio_data['artist'], audio_data['title']
            
            rating = random.randint(3, 5)  # 좋아요이므로 3점 이상
            
            # 좋아요 곡 정보
            user_profiles[user_id]['liked_tracks'].append({
                'artist': artist,
                'title': title,
                'rating': rating
            })
            
            # 상호작용 데이터
            interactions.append({
                'user_id': user_id,
                'artist': artist,
                'title': title,
                'rating': rating,
                'interaction_type': 'like'
            })
    
    print(f"합성 데이터 생성 완료!")
    print(f"상호작용: {len(interactions)}개")
    print(f"사용자: {len(user_profiles)}개")
    print(f"곡: {len(audio_features_data)}개")
    
    return interactions, user_profiles, audio_features_data, lyrics_embeddings

def main():
    """메인 학습 함수"""
    print("=== 음악 추천 모델 학습 시작 ===")
    
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"사용 디바이스: {device}")
    
    # 학습 데이터 로드 (실제 데이터가 없으면 합성 데이터 사용)
    try:
        interactions, user_profiles, audio_features_data, lyrics_embeddings = load_training_data()
    except (FileNotFoundError, KeyError):
        print("실제 데이터를 찾을 수 없어 합성 데이터를 사용합니다.")
        interactions, user_profiles, audio_features_data, lyrics_embeddings = create_synthetic_training_data()
    
    # 모델 설정
    config = {
        'user_embedding_dim': 64,
        'lyrics_embedding_dim': 384,
        'audio_feature_dim': 13,
        'hidden_dims': [256, 128, 64],
        'dropout_rate': 0.3,
        'num_genres': 20
    }
    
    # 모델 생성
    model = MusicRecommenderModel(config)
    print(f"모델 파라미터 수: {sum(p.numel() for p in model.parameters()):,}")
    
    # 사용자 특징 추출기
    user_extractor = UserFeatureExtractor()
    
    # 데이터셋 생성
    dataset = MusicRecommendationDataset(
        interactions=interactions,
        user_profiles=user_profiles,
        audio_features_data=audio_features_data,
        lyrics_embeddings=lyrics_embeddings,
        user_feature_extractor=user_extractor,
        negative_sampling_ratio=3
    )
    
    # 훈련/검증 분할
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    # 데이터로더 생성
    batch_size = 64
    train_dataloader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    
    print(f"훈련 배치 수: {len(train_dataloader)}")
    print(f"검증 배치 수: {len(val_dataloader)}")
    
    # 트레이너 생성 및 학습
    trainer = MusicRecommenderTrainer(model, device)
    
    history = trainer.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        num_epochs=50,
        learning_rate=1e-3,
        weight_decay=1e-4
    )
    
    # 학습 이력 시각화
    trainer.plot_training_history()
    
    print("=== 학습 완료 ===")
    
    # 간단한 테스트
    print("\n=== 학습된 모델 테스트 ===")
    model.eval()
    
    # 테스트 샘플 하나 선택
    test_sample = val_dataset[0]
    
    with torch.no_grad():
        user_features = test_sample['user_features'].unsqueeze(0).to(device)
        lyrics_embedding = test_sample['lyrics_embedding'].unsqueeze(0).to(device)
        audio_features = test_sample['audio_features'].unsqueeze(0).to(device)
        
        prediction = model(user_features, lyrics_embedding, audio_features)
        
        print(f"실제 레이블: {test_sample['label']:.1f}")
        print(f"예측 점수: {prediction.item():.4f}")
        print(f"예측 레이블: {1 if prediction.item() > 0.5 else 0}")

if __name__ == "__main__":
    main()