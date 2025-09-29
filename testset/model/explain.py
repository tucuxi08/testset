"""
SHAP을 활용한 XAI (eXplainable AI) 모듈
음악 추천 모델의 예측에 대한 설명 생성 및 시각화
🔄 변경사항: 시각화 친화적 데이터, 비교 기능, 오류 메시지 추가
"""

import torch
import torch.nn as nn
import numpy as np
import shap
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import json
import seaborn as sns
from collections import defaultdict

from model.recommender import MusicRecommenderModel, UserFeatureExtractor, AudioFeatureProcessor

class ModelWrapper:
    """SHAP을 위한 모델 래퍼 클래스"""
    
    def __init__(self, model: MusicRecommenderModel, device: torch.device):
        """
        Args:
            model: 학습된 추천 모델
            device: 연산 디바이스
        """
        self.model = model
        self.device = device
        self.model.eval()
    
    def __call__(self, combined_features: np.ndarray) -> np.ndarray:
        """
        SHAP에서 호출되는 예측 함수
        
        Args:
            combined_features: 결합된 특징 배열 [batch_size, total_features]
            
        Returns:
            np.ndarray: 예측 확률 [batch_size]
        """
        # numpy array를 torch tensor로 변환
        features_tensor = torch.FloatTensor(combined_features).to(self.device)
        
        with torch.no_grad():
            # 특징을 user, lyrics, audio로 분리
            user_dim = 64 + 20 + 10  # user_embedding + genres + profile
            lyrics_dim = 384
            audio_dim = 13
            
            user_features = features_tensor[:, :user_dim]
            lyrics_features = features_tensor[:, user_dim:user_dim+lyrics_dim]
            audio_features = features_tensor[:, user_dim+lyrics_dim:user_dim+lyrics_dim+audio_dim]
            
            # 모델 예측
            predictions = self.model(user_features, lyrics_features, audio_features)
            
        return predictions.cpu().numpy().flatten()

class MusicRecommendationExplainer:
    """음악 추천 설명 생성 클래스"""
    
    def __init__(self, model: MusicRecommenderModel, device: torch.device,
                 user_feature_extractor: UserFeatureExtractor):
        """
        Args:
            model: 학습된 추천 모델
            device: 연산 디바이스
            user_feature_extractor: 사용자 특징 추출기
        """
        self.model = model
        self.device = device
        self.user_extractor = user_feature_extractor
        self.model_wrapper = ModelWrapper(model, device)
        
        # 특징 차원 정의
        self.user_dim = 64 + 20 + 10  # user_embedding + genres + profile
        self.lyrics_dim = 384
        self.audio_dim = 13
        self.total_dim = self.user_dim + self.lyrics_dim + self.audio_dim
        
        # 특징 그룹 정의 (XAI 설명용)
        self.feature_groups = {
            'user': list(range(0, self.user_dim)),
            'lyrics': list(range(self.user_dim, self.user_dim + self.lyrics_dim)),
            'audio': list(range(self.user_dim + self.lyrics_dim, self.total_dim))
        }
        
        # SHAP 설명기 (초기화는 나중에)
        self.explainer = None
        self.background_data = None
    
    def prepare_shap_explainer(self, background_samples: List[Dict], 
                              user_profiles: Dict, audio_features_data: Dict,
                              lyrics_embeddings: Dict, num_background: int = 100):
        """
        SHAP 설명기 초기화 및 배경 데이터 준비
        
        Args:
            background_samples: 배경 샘플들
            user_profiles: 사용자 프로필 데이터
            audio_features_data: 오디오 특징 데이터
            lyrics_embeddings: 가사 임베딩 데이터
            num_background: 배경 데이터 샘플 수
        """
        print("SHAP 설명기 초기화 중...")
        
        # 배경 데이터 생성
        background_features = []
        
        for i, sample in enumerate(background_samples[:num_background]):
            try:
                # 사용자 특징
                user_id = sample['user_id']
                if user_id not in user_profiles:
                    continue
                
                user_profile = user_profiles[user_id]
                liked_tracks = user_profile.get('liked_tracks', [])
                user_features = self.user_extractor.extract_user_features(
                    user_profile, liked_tracks, audio_features_data
                )
                
                # 곡 특징
                song_key = f"{sample['artist']}_{sample['title']}".replace(" ", "_")
                
                if song_key not in audio_features_data or song_key not in lyrics_embeddings:
                    continue
                
                lyrics_embedding = torch.tensor(lyrics_embeddings[song_key], dtype=torch.float32)
                audio_features = AudioFeatureProcessor.normalize_audio_features(
                    audio_features_data[song_key]
                )
                
                # 결합된 특징
                combined_features = torch.cat([user_features, lyrics_embedding, audio_features])
                background_features.append(combined_features.numpy())
                
            except Exception as e:
                print(f"배경 샘플 {i} 처리 중 오류: {e}")
                continue
        
        if not background_features:
            raise ValueError("유효한 배경 샘플이 없습니다.")
        
        self.background_data = np.array(background_features)
        
        # SHAP Explainer 생성 (KernelExplainer 사용)
        self.explainer = shap.KernelExplainer(
            self.model_wrapper, 
            self.background_data,
            link="identity"  # 회귀 문제이므로
        )
        
        print(f"SHAP 설명기 초기화 완료 (배경 샘플: {len(background_features)}개)")
    
    def explain_prediction(self, user_profile: Dict, song_info: Dict,
                          liked_tracks: List[Dict], audio_features_data: Dict,
                          lyrics_embeddings: Dict, max_evals: int = 100) -> Dict:
        """
        단일 예측에 대한 SHAP 설명 생성
        
        Args:
            user_profile: 사용자 프로필
            song_info: 곡 정보 {'artist': str, 'title': str}
            liked_tracks: 사용자 좋아요 곡 리스트
            audio_features_data: 오디오 특징 데이터
            lyrics_embeddings: 가사 임베딩 데이터
            max_evals: SHAP 최대 평가 횟수
            
        Returns:
            Dict: 설명 결과
        """
        if self.explainer is None:
            raise ValueError("SHAP 설명기가 초기화되지 않았습니다. prepare_shap_explainer를 먼저 호출하세요.")
        
        # 입력 특징 준비
        user_features = self.user_extractor.extract_user_features(
            user_profile, liked_tracks, audio_features_data
        )
        
        song_key = f"{song_info['artist']}_{song_info['title']}".replace(" ", "_")
        
        if song_key not in audio_features_data or song_key not in lyrics_embeddings:
            raise ValueError(f"곡 데이터를 찾을 수 없습니다: {song_key}")
        
        lyrics_embedding = torch.tensor(lyrics_embeddings[song_key], dtype=torch.float32)
        audio_features = AudioFeatureProcessor.normalize_audio_features(
            audio_features_data[song_key]
        )
        
        # 결합된 특징
        combined_features = torch.cat([user_features, lyrics_embedding, audio_features])
        input_features = combined_features.numpy().reshape(1, -1)
        
        # 원본 예측
        original_prediction = self.model_wrapper(input_features)[0]
        
        # SHAP 값 계산
        print("SHAP 값 계산 중...")
        shap_values = self.explainer.shap_values(input_features, nsamples=max_evals)
        
        # 그룹별 SHAP 값 집계
        group_contributions = {}
        group_shap_values = {}
        
        for group_name, indices in self.feature_groups.items():
            group_shap = shap_values[0][indices]
            group_contributions[group_name] = np.sum(group_shap)
            group_shap_values[group_name] = group_shap
        
        # 기여도 비율 계산
        total_abs_contribution = sum(abs(contrib) for contrib in group_contributions.values())
        
        contribution_percentages = {}
        if total_abs_contribution > 0:
            for group_name, contrib in group_contributions.items():
                contribution_percentages[group_name] = abs(contrib) / total_abs_contribution * 100
        else:
            contribution_percentages = {group: 33.33 for group in group_contributions.keys()}
        
        # 🔄 변경사항: 시각화 친화적 데이터와 오류 메시지 추가
        explanation = {
            'song_info': song_info,
            'prediction_score': float(original_prediction),
            'baseline_score': float(self.explainer.expected_value),
            'group_contributions': {k: float(v) for k, v in group_contributions.items()},
            'contribution_percentages': {k: float(v) for k, v in contribution_percentages.items()},
            'detailed_shap_values': {k: v.tolist() for k, v in group_shap_values.items()},
            'feature_groups': self.feature_groups,
            
            # 🔄 신규 추가: 시각화용 데이터
            'visualization_data': {
                'pie_chart': {
                    'labels': list(contribution_percentages.keys()),
                    'values': list(contribution_percentages.values()),
                    'colors': ['#ff9999', '#66b3ff', '#99ff99'],  # 사용자, 가사, 오디오
                    'title': f"기여도 분석: {song_info['artist']} - {song_info['title']}"
                },
                'bar_chart': {
                    'categories': ['사용자 선호도', '가사 유사성', '오디오 특징'],
                    'values': [
                        contribution_percentages.get('user', 0),
                        contribution_percentages.get('lyrics', 0),
                        contribution_percentages.get('audio', 0)
                    ],
                    'colors': ['#ff6b6b', '#4ecdc4', '#45b7d1'],
                    'title': '요소별 기여도 (%)',
                    'ylabel': '기여도 비율 (%)',
                    'xlabel': '추천 요소'
                }
            },
            
            # 🔄 신규 추가: 데이터 품질 및 오류 정보
            'data_quality': {
                'has_lyrics_data': song_key in lyrics_embeddings,
                'has_audio_features': song_key in audio_features_data,
                'has_user_history': len(liked_tracks) > 0,
                'explanation_confidence': 'high' if max(contribution_percentages.values()) < 80 else 'medium'
            },
            
            # 🔄 신규 추가: 사용자 친화적 설명 메시지
            'explanation_messages': self._generate_explanation_messages(
                contribution_percentages, song_info, song_key, 
                lyrics_embeddings, audio_features_data, liked_tracks
            )
        }
        
        return explanation
    
    def _generate_explanation_messages(self, contribution_percentages: Dict, 
                                     song_info: Dict, song_key: str,
                                     lyrics_embeddings: Dict, audio_features_data: Dict,
                                     liked_tracks: List[Dict]) -> Dict:
        """
        🔄 신규 추가: 사용자 친화적 설명 메시지 생성
        
        Args:
            contribution_percentages: 기여도 백분율
            song_info: 곡 정보
            song_key: 곡 키
            lyrics_embeddings: 가사 임베딩 데이터
            audio_features_data: 오디오 특징 데이터
            liked_tracks: 사용자 좋아요 곡 리스트
            
        Returns:
            Dict: 설명 메시지들
        """
        messages = {
            'primary_reason': '',
            'secondary_factors': [],
            'data_warnings': [],
            'recommendation_confidence': '',
            'detailed_explanations': {}
        }
        
        # 주요 기여 요소 파악
        max_contributor = max(contribution_percentages, key=contribution_percentages.get)
        max_percentage = contribution_percentages[max_contributor]
        
        # 주요 추천 근거 메시지
        if max_contributor == 'user':
            if max_percentage > 60:
                messages['primary_reason'] = f"🎯 회원님의 과거 취향과 매우 유사한 곡입니다 ({max_percentage:.1f}%)"
            else:
                messages['primary_reason'] = f"👤 회원님의 선호도가 주로 반영되었습니다 ({max_percentage:.1f}%)"
        elif max_contributor == 'lyrics':
            if max_percentage > 60:
                messages['primary_reason'] = f"📝 가사 내용이 회원님 취향과 매우 잘 맞습니다 ({max_percentage:.1f}%)"
            else:
                messages['primary_reason'] = f"🎤 가사의 분위기나 주제가 반영되었습니다 ({max_percentage:.1f}%)"
        else:  # audio
            if max_percentage > 60:
                messages['primary_reason'] = f"🎵 음악적 특성(리듬, 에너지 등)이 취향과 매우 잘 맞습니다 ({max_percentage:.1f}%)"
            else:
                messages['primary_reason'] = f"🎶 곡의 음악적 스타일이 주로 고려되었습니다 ({max_percentage:.1f}%)"
        
        # 부차적 요소들
        sorted_contributors = sorted(contribution_percentages.items(), key=lambda x: x[1], reverse=True)
        
        for contributor, percentage in sorted_contributors[1:]:
            if percentage > 15:  # 15% 이상만 언급
                if contributor == 'user':
                    messages['secondary_factors'].append(f"개인 취향도 {percentage:.1f}% 반영됨")
                elif contributor == 'lyrics':
                    messages['secondary_factors'].append(f"가사 요소도 {percentage:.1f}% 고려됨")
                else:
                    messages['secondary_factors'].append(f"음악적 특성도 {percentage:.1f}% 반영됨")
        
        # 데이터 품질 경고
        if song_key not in lyrics_embeddings:
            messages['data_warnings'].append("⚠️ 가사 데이터 없음 → 사용자 선호도와 음악적 특성 기반 추천")
        
        if song_key not in audio_features_data:
            messages['data_warnings'].append("⚠️ 오디오 특징 없음 → 사용자 선호도와 가사 기반 추천")
        
        if len(liked_tracks) == 0:
            messages['data_warnings'].append("⚠️ 좋아요 곡 부족 → 일반적 선호도 패턴 기반 추천")
        elif len(liked_tracks) < 5:
            messages['data_warnings'].append("💡 더 많은 좋아요 곡을 추가하면 추천 정확도가 향상됩니다")
        
        # 추천 신뢰도
        if max_percentage > 70:
            messages['recommendation_confidence'] = "🔥 매우 높은 신뢰도"
        elif max_percentage > 50:
            messages['recommendation_confidence'] = "✅ 높은 신뢰도"
        elif max_percentage > 35:
            messages['recommendation_confidence'] = "📊 보통 신뢰도"
        else:
            messages['recommendation_confidence'] = "🤔 낮은 신뢰도 - 다양한 요소가 고루 반영됨"
        
        # 상세 설명
        messages['detailed_explanations'] = {
            'user_explanation': self._get_user_factor_explanation(
                contribution_percentages.get('user', 0), liked_tracks
            ),
            'lyrics_explanation': self._get_lyrics_factor_explanation(
                contribution_percentages.get('lyrics', 0), song_key, lyrics_embeddings
            ),
            'audio_explanation': self._get_audio_factor_explanation(
                contribution_percentages.get('audio', 0), song_key, audio_features_data
            )
        }
        
        return messages
    
    def _get_user_factor_explanation(self, contribution: float, liked_tracks: List[Dict]) -> str:
        """사용자 요소 상세 설명"""
        if contribution > 60:
            return f"회원님이 좋아요 누른 {len(liked_tracks)}곡과 매우 유사한 패턴을 보입니다."
        elif contribution > 30:
            return f"회원님의 음악 취향이 어느 정도 반영되었습니다."
        elif contribution > 10:
            return f"개인 취향이 부분적으로 고려되었습니다."
        else:
            return f"개인화 요소는 최소한으로 반영되었습니다."
    
    def _get_lyrics_factor_explanation(self, contribution: float, song_key: str, 
                                     lyrics_embeddings: Dict) -> str:
        """가사 요소 상세 설명"""
        if song_key not in lyrics_embeddings:
            return "가사 정보가 없어 이 요소는 고려되지 않았습니다."
        
        if contribution > 60:
            return "가사의 내용, 분위기, 메시지가 회원님 취향과 매우 잘 맞습니다."
        elif contribution > 30:
            return "가사의 톤이나 주제가 적절히 반영되었습니다."
        elif contribution > 10:
            return "가사 요소가 부분적으로 고려되었습니다."
        else:
            return "가사보다는 다른 요소들이 더 중요하게 작용했습니다."
    
    def _get_audio_factor_explanation(self, contribution: float, song_key: str,
                                    audio_features_data: Dict) -> str:
        """오디오 요소 상세 설명"""
        if song_key not in audio_features_data:
            return "오디오 특징 정보가 없어 이 요소는 고려되지 않았습니다."
        
        audio_data = audio_features_data[song_key]
        
        # 주요 특징들 분석
        features_desc = []
        if audio_data.get('energy', 0) > 0.7:
            features_desc.append("높은 에너지")
        if audio_data.get('danceability', 0) > 0.7:
            features_desc.append("춤추기 좋은")
        if audio_data.get('valence', 0) > 0.7:
            features_desc.append("밝은 분위기")
        elif audio_data.get('valence', 0) < 0.3:
            features_desc.append("차분한 분위기")
        
        feature_text = ", ".join(features_desc) if features_desc else "다양한 음악적"
        
        if contribution > 60:
            return f"곡의 {feature_text} 특성이 회원님 취향과 매우 잘 맞습니다."
        elif contribution > 30:
            return f"{feature_text} 요소들이 적절히 고려되었습니다."
        elif contribution > 10:
            return f"음악적 특성이 부분적으로 반영되었습니다."
        else:
            return f"다른 요소들이 음악적 특성보다 더 중요하게 작용했습니다."
    
    def compare_explanations(self, initial_explanation: Dict, rerank_explanation: Dict) -> Dict:
        """
        🔄 신규 추가: 첫 추천 vs 재추천 기여도 비교
        
        Args:
            initial_explanation: 첫 추천 설명
            rerank_explanation: 재추천 설명
            
        Returns:
            Dict: 비교 분석 결과
        """
        initial_contrib = initial_explanation.get('contribution_percentages', {})
        rerank_contrib = rerank_explanation.get('contribution_percentages', {})
        
        # 기여도 변화 계산
        changes = {}
        for factor in ['user', 'lyrics', 'audio']:
            initial_val = initial_contrib.get(factor, 0)
            rerank_val = rerank_contrib.get(factor, 0)
            changes[factor] = rerank_val - initial_val
        
        # 가장 큰 변화
        max_change_factor = max(changes, key=lambda k: abs(changes[k]))
        max_change_value = changes[max_change_factor]
        
        # 점수 변화
        initial_score = initial_explanation.get('prediction_score', 0)
        rerank_score = rerank_explanation.get('prediction_score', 0)
        score_improvement = rerank_score - initial_score
        
        return {
            'comparison_summary': {
                'score_change': score_improvement,
                'score_improvement_percentage': (score_improvement / initial_score * 100) if initial_score > 0 else 0,
                'most_changed_factor': max_change_factor,
                'max_change_value': max_change_value
            },
            'factor_changes': changes,
            'change_analysis': {
                'primary_shift': self._analyze_primary_shift(changes, max_change_factor, max_change_value),
                'overall_effect': self._analyze_overall_effect(score_improvement, changes),
                'recommendation_quality': self._assess_rerank_quality(score_improvement, changes)
            },
            
            # 🔄 신규 추가: 비교 시각화용 데이터
            'comparison_visualization': {
                'before_after_chart': {
                    'categories': ['사용자', '가사', '오디오'],
                    'before_values': [
                        initial_contrib.get('user', 0),
                        initial_contrib.get('lyrics', 0),
                        initial_contrib.get('audio', 0)
                    ],
                    'after_values': [
                        rerank_contrib.get('user', 0),
                        rerank_contrib.get('lyrics', 0),
                        rerank_contrib.get('audio', 0)
                    ],
                    'title': '재추천 전후 기여도 비교',
                    'ylabel': '기여도 (%)'
                },
                'change_waterfall': {
                    'factors': list(changes.keys()),
                    'changes': list(changes.values()),
                    'colors': ['green' if x > 0 else 'red' for x in changes.values()],
                    'title': '요소별 기여도 변화',
                    'ylabel': '기여도 변화 (%)'
                }
            }
        }
    
    def _analyze_primary_shift(self, changes: Dict, max_change_factor: str, max_change_value: float) -> str:
        """주요 변화 분석"""
        if abs(max_change_value) < 5:
            return "미미한 변화 - 재추천 가중치 조정 효과가 제한적"
        
        direction = "증가" if max_change_value > 0 else "감소"
        factor_name = {'user': '사용자 선호도', 'lyrics': '가사 유사성', 'audio': '음악적 특성'}[max_change_factor]
        
        if abs(max_change_value) > 20:
            return f"🔄 {factor_name} 비중이 크게 {direction}함 ({max_change_value:+.1f}%p)"
        else:
            return f"📊 {factor_name} 비중이 {direction}함 ({max_change_value:+.1f}%p)"
    
    def _analyze_overall_effect(self, score_improvement: float, changes: Dict) -> str:
        """전체적 효과 분석"""
        if score_improvement > 0.1:
            return f"✅ 재추천으로 예측 점수가 {score_improvement:.3f}점 향상됨"
        elif score_improvement > 0.05:
            return f"📈 재추천으로 예측 점수가 소폭 향상됨 ({score_improvement:.3f})"
        elif score_improvement > -0.05:
            return f"➖ 재추천 효과가 미미함 ({score_improvement:+.3f})"
        else:
            return f"⚠️ 재추천으로 예측 점수가 하락함 ({score_improvement:.3f})"
    
    def _assess_rerank_quality(self, score_improvement: float, changes: Dict) -> str:
        """재추천 품질 평가"""
        significant_changes = sum(1 for change in changes.values() if abs(change) > 10)
        
        if score_improvement > 0.1 and significant_changes >= 1:
            return "🎯 매우 효과적인 재추천"
        elif score_improvement > 0.05:
            return "👍 효과적인 재추천"
        elif score_improvement > 0:
            return "📊 부분적으로 효과적인 재추천"
        else:
            return "🤔 재추천 효과 의문 - 가중치 재조정 권장"

    def explain_multiple_predictions(self, user_profile: Dict, song_list: List[Dict],
                                   liked_tracks: List[Dict], audio_features_data: Dict,
                                   lyrics_data: Dict) -> List[Dict]:
        """
        여러 곡에 대한 설명 생성
        
        Args:
            user_profile: 사용자 프로필
            song_list: 곡 리스트
            liked_tracks: 사용자 좋아요 곡 리스트
            audio_features_data: 오디오 특징 데이터
            lyrics_data: 가사 데이터
            
        Returns:
            List[Dict]: 곡별 설명 리스트
        """
        explanations = []
        
        for i, song_info in enumerate(song_list):
            print(f"설명 생성 중... ({i+1}/{len(song_list)}) {song_info['artist']} - {song_info['title']}")
            
            try:
                explanation = self.explain_prediction(
                    user_profile, song_info, liked_tracks, 
                    audio_features_data, lyrics_data, 
                    max_evals=50  # 속도를 위해 평가 횟수 줄임
                )
                explanations.append(explanation)
                
            except Exception as e:
                print(f"설명 생성 실패: {e}")
                # 기본 설명 추가
                explanations.append({
                    'song_info': song_info,
                    'prediction_score': 0.5,
                    'baseline_score': 0.5,
                    'group_contributions': {'user': 0.0, 'lyrics': 0.0, 'audio': 0.0},
                    'contribution_percentages': {'user': 33.33, 'lyrics': 33.33, 'audio': 33.33},
                    'error': str(e)
                })
        
        return explanations

class XAIVisualizer:
    """XAI 결과 시각화 클래스"""
    
    @staticmethod
    def plot_contribution_percentages(explanation: Dict, save_path: Optional[str] = None) -> None:
        """
        그룹별 기여도 비율을 파이 차트로 시각화
        
        Args:
            explanation: 설명 결과
            save_path: 저장 경로 (선택사항)
        """
        percentages = explanation['contribution_percentages']
        song_info = explanation['song_info']
        
        # 한글 폰트 설정 (한국 곡 제목 지원)
        plt.rcParams['font.family'] = ['DejaVu Sans', 'Arial Unicode MS', 'Malgun Gothic']
        
        # 파이 차트 생성
        fig, ax = plt.subplots(figsize=(10, 8))
        
        labels = list(percentages.keys())
        sizes = list(percentages.values())
        colors = ['#ff9999', '#66b3ff', '#99ff99']  # 사용자, 가사, 오디오
        
        wedges, texts, autotexts = ax.pie(
            sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=90, textprops={'fontsize': 12}
        )
        
        # 제목 설정
        title = f"기여도 분석: {song_info['artist']} - {song_info['title']}\n"
        title += f"추천 점수: {explanation['prediction_score']:.3f}"
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # 범례 추가
        legend_labels = [
            f"사용자 선호도 ({percentages.get('user', 0):.1f}%)",
            f"가사 유사성 ({percentages.get('lyrics', 0):.1f}%)",
            f"오디오 특징 ({percentages.get('audio', 0):.1f}%)"
        ]
        ax.legend(wedges, legend_labels, title="기여 요소", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"기여도 차트가 {save_path}에 저장되었습니다.")
        
        plt.show()
    
    @staticmethod
    def plot_multiple_contributions(explanations: List[Dict], save_path: Optional[str] = None) -> None:
        """
        여러 곡의 기여도를 막대 그래프로 비교 시각화
        
        Args:
            explanations: 설명 결과 리스트
            save_path: 저장 경로 (선택사항)
        """
        if not explanations:
            print("시각화할 설명이 없습니다.")
            return
        
        # 데이터 준비
        song_names = []
        user_contribs = []
        lyrics_contribs = []
        audio_contribs = []
        scores = []
        
        for exp in explanations:
            song_info = exp['song_info']
            song_name = f"{song_info['artist']}\n{song_info['title']}"
            song_names.append(song_name)
            
            percentages = exp['contribution_percentages']
            user_contribs.append(percentages.get('user', 0))
            lyrics_contribs.append(percentages.get('lyrics', 0))
            audio_contribs.append(percentages.get('audio', 0))
            scores.append(exp['prediction_score'])
        
        # 그래프 생성
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
        
        x = np.arange(len(song_names))
        width = 0.8
        
        # 1. 스택 바 차트 (기여도 비율)
        ax1.bar(x, user_contribs, width, label='사용자 선호도', color='#ff9999', alpha=0.8)
        ax1.bar(x, lyrics_contribs, width, bottom=user_contribs, label='가사 유사성', color='#66b3ff', alpha=0.8)
        
        lyrics_bottom = np.array(user_contribs) + np.array(lyrics_contribs)
        ax1.bar(x, audio_contribs, width, bottom=lyrics_bottom, label='오디오 특징', color='#99ff99', alpha=0.8)
        
        ax1.set_ylabel('기여도 비율 (%)')
        ax1.set_title('곡별 XAI 기여도 분석', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(song_names, rotation=45, ha='right', fontsize=10)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. 추천 점수 차트
        bars = ax2.bar(x, scores, width, color='skyblue', alpha=0.7)
        ax2.set_ylabel('추천 점수')
        ax2.set_title('곡별 추천 점수', fontsize=14, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(song_names, rotation=45, ha='right', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 막대 위에 점수 표시
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{scores[i]:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"비교 차트가 {save_path}에 저장되었습니다.")
        
        plt.show()
    
    @staticmethod
    def create_explanation_report(explanations: List[Dict], user_profile: Dict,
                                save_path: str = "explanation_report.json") -> Dict:
        """
        설명 결과를 종합한 리포트 생성
        
        Args:
            explanations: 설명 결과 리스트
            user_profile: 사용자 프로필
            save_path: 리포트 저장 경로
            
        Returns:
            Dict: 리포트 데이터
        """
        if not explanations:
            return {}
        
        # 통계 계산
        avg_score = np.mean([exp['prediction_score'] for exp in explanations])
        
        avg_contributions = {
            'user': np.mean([exp['contribution_percentages'].get('user', 0) for exp in explanations]),
            'lyrics': np.mean([exp['contribution_percentages'].get('lyrics', 0) for exp in explanations]),
            'audio': np.mean([exp['contribution_percentages'].get('audio', 0) for exp in explanations])
        }
        
        # 가장 영향력 있는 요소
        dominant_factor = max(avg_contributions, key=avg_contributions.get)
        
        # 리포트 생성
        report = {
            'user_profile': {
                'username': user_profile.get('username', 'Unknown'),
                'preferred_genres': user_profile.get('preferred_genres', []),
                'age_group': user_profile.get('age_group', 'Unknown'),
                'activity_preference': user_profile.get('activity_preference', 'Unknown')
            },
            'analysis_summary': {
                'total_songs_analyzed': len(explanations),
                'average_recommendation_score': round(avg_score, 3),
                'dominant_influence_factor': dominant_factor,
                'average_contributions': {k: round(v, 2) for k, v in avg_contributions.items()}
            },
            'detailed_explanations': explanations,
            'insights': []
        }
        
        # 인사이트 생성
        if avg_contributions['user'] > 50:
            report['insights'].append("사용자의 과거 선호도가 추천에 가장 큰 영향을 미치고 있습니다.")
        
        if avg_contributions['lyrics'] > 40:
            report['insights'].append("가사 내용이 추천 결정에 중요한 역할을 하고 있습니다.")
        
        if avg_contributions['audio'] > 40:
            report['insights'].append("음악의 오디오 특성(리듬, 에너지 등)이 추천에 큰 영향을 주고 있습니다.")
        
        if avg_score > 0.7:
            report['insights'].append("전반적으로 높은 추천 점수를 보이며, 사용자 취향과 잘 맞는 곡들입니다.")
        elif avg_score < 0.3:
            report['insights'].append("추천 점수가 낮아 사용자 취향과 다른 곡들이 많이 포함되어 있습니다.")
        
        # JSON 파일로 저장
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"설명 리포트가 {save_path}에 저장되었습니다.")
        
        return report

# 유틸리티 함수들
def load_explainer_from_training_data(model_path: str, training_data_path: str) -> MusicRecommendationExplainer:
    """
    학습된 모델과 훈련 데이터를 로드하여 설명기 생성
    
    Args:
        model_path: 모델 파일 경로
        training_data_path: 훈련 데이터 경로
        
    Returns:
        MusicRecommendationExplainer: 초기화된 설명기
    """
    from model.recommender import ModelManager
    
    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 모델 로드
    model_manager = ModelManager(model_path)
    model, config = model_manager.load_model(device)
    
    # 사용자 특징 추출기
    user_extractor = UserFeatureExtractor()
    
    # 설명기 생성
    explainer = MusicRecommendationExplainer(model, device, user_extractor)
    
    return explainer

def quick_explain(user_profile: Dict, song_info: Dict, 
                 model_path: str = "model/music_recommender.pth") -> Dict:
    """
    빠른 설명 생성 (단일 곡)
    
    Args:
        user_profile: 사용자 프로필
        song_info: 곡 정보
        model_path: 모델 경로
        
    Returns:
        Dict: 설명 결과
    """
    try:
        # 필요한 데이터 로드
        with open('data/audio_features_data.json', 'r') as f:
            audio_data = json.load(f)
        
        with open('data/lyrics_embeddings.json', 'r') as f:  # 가사 임베딩 캐시 파일
            lyrics_data = json.load(f)
        
        # 오디오 데이터를 딕셔너리로 변환
        audio_features_data = {}
        for item in audio_data:
            song_key = f"{item['artist']}_{item['title']}".replace(" ", "_")
            audio_features_data[song_key] = item
        
        # 설명기 로드
        explainer = load_explainer_from_training_data(model_path, "")
        
        # 배경 데이터는 간단히 생성 (실제로는 훈련 데이터 사용)
        background_samples = [
            {'user_id': 'sample_user', 'artist': 'Sample Artist', 'title': 'Sample Song'}
        ]
        
        # 설명 생성
        explanation = explainer.explain_prediction(
            user_profile, song_info, 
            user_profile.get('liked_tracks', []),
            audio_features_data, lyrics_data
        )
        
        return explanation
        
    except Exception as e:
        print(f"설명 생성 중 오류: {e}")
        return {
            'song_info': song_info,
            'prediction_score': 0.5,
            'contribution_percentages': {'user': 33.33, 'lyrics': 33.33, 'audio': 33.33},
            'error': str(e)
        }

# 사용 예시 및 테스트 코드
if __name__ == "__main__":
    print("=== XAI 설명 모듈 테스트 ===")
    
    # 테스트용 사용자 프로필
    test_user_profile = {
        'username': 'test_user',
        'age_group': '20-29',
        'preferred_genres': ['K-Pop', 'Pop'],
        'listening_time_preference': 'evening',
        'activity_preference': 'relax',
        'liked_tracks': [
            {'artist': 'BTS', 'title': 'Dynamite', 'rating': 5},
            {'artist': 'IU', 'title': 'Through the Night', 'rating': 4}
        ]
    }
    
    # 테스트용 곡 정보
    test_songs = [
        {'artist': 'NewJeans', 'title': 'Attention'},
        {'artist': 'BLACKPINK', 'title': 'DDU-DU DDU-DU'},
        {'artist': 'Ed Sheeran', 'title': 'Shape of You'}
    ]
    
    print("빠른 설명 테스트...")
    for song in test_songs:
        print(f"\n{song['artist']} - {song['title']}:")
        
        try:
            explanation = quick_explain(test_user_profile, song)
            
            print(f"  추천 점수: {explanation['prediction_score']:.3f}")
            print(f"  기여도:")
            for factor, percent in explanation['contribution_percentages'].items():
                print(f"    {factor}: {percent:.1f}%")
                
        except Exception as e:
            print(f"  오류: {e}")
    
    print("\n=== 테스트 완료 ===")