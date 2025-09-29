"""
재추천 시스템 모듈
사용자가 조절한 가중치를 반영하여 추천 결과 재계산 및 재순위화
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import json
import copy
from collections import defaultdict

class RecommendationReranker:
    """추천 결과 재순위화 클래스"""
    
    def __init__(self):
        """재순위화 시스템 초기화"""
        self.default_weights = {
            'user': 1.0,
            'lyrics': 1.0, 
            'audio': 1.0
        }
        
        # 가중치 조절 범위 설정
        self.weight_ranges = {
            'user': (0.1, 2.0),      # 사용자 가중치 범위
            'lyrics': (0.1, 2.0),    # 가사 가중치 범위
            'audio': (0.1, 2.0)      # 오디오 가중치 범위
        }
    
    def apply_user_weights(self, recommendations: List[Dict], 
                          user_weights: Dict[str, float],
                          normalize_weights: bool = True) -> List[Dict]:
        """
        사용자 정의 가중치를 적용하여 추천 점수 재계산
        
        Args:
            recommendations: 원본 추천 결과 리스트
            user_weights: 사용자 정의 가중치 {'user': float, 'lyrics': float, 'audio': float}
            normalize_weights: 가중치 정규화 여부
            
        Returns:
            List[Dict]: 재계산된 추천 결과 (점수 순 정렬)
        """
        # 가중치 검증 및 정규화
        validated_weights = self._validate_and_normalize_weights(user_weights, normalize_weights)
        
        reranked_recommendations = []
        
        for rec in recommendations:
            # 원본 임베딩이 있는 경우 사용
            if 'embeddings' in rec and rec['embeddings']:
                new_score = self._calculate_weighted_score_from_embeddings(
                    rec['embeddings'], validated_weights
                )
            else:
                # 임베딩이 없는 경우 기존 점수에 가중치 적용
                new_score = self._calculate_weighted_score_simple(
                    rec['score'], validated_weights
                )
            
            # 새로운 추천 항목 생성
            new_rec = copy.deepcopy(rec)
            new_rec['original_score'] = rec['score']
            new_rec['reranked_score'] = new_score
            new_rec['score'] = new_score
            new_rec['applied_weights'] = validated_weights.copy()
            
            reranked_recommendations.append(new_rec)
        
        # 새로운 점수 기준으로 정렬
        reranked_recommendations.sort(key=lambda x: x['reranked_score'], reverse=True)
        
        return reranked_recommendations
    
    def _validate_and_normalize_weights(self, user_weights: Dict[str, float],
                                      normalize: bool = True) -> Dict[str, float]:
        """가중치 검증 및 정규화"""
        validated_weights = {}
        
        for factor in ['user', 'lyrics', 'audio']:
            weight = user_weights.get(factor, 1.0)
            
            # 범위 검증
            min_weight, max_weight = self.weight_ranges[factor]
            weight = max(min_weight, min(max_weight, weight))
            
            validated_weights[factor] = weight
        
        # 정규화 (합이 3이 되도록)
        if normalize:
            total_weight = sum(validated_weights.values())
            if total_weight > 0:
                for factor in validated_weights:
                    validated_weights[factor] = (validated_weights[factor] / total_weight) * 3.0
        
        return validated_weights
    
    def _calculate_weighted_score_from_embeddings(self, embeddings: Dict,
                                                weights: Dict[str, float]) -> float:
        """임베딩을 사용한 가중치 적용 점수 계산"""
        try:
            # 각 모달리티의 기여도 계산 (L2 norm 사용)
            contributions = {}
            
            for factor in ['user', 'lyrics', 'audio']:
                embedding_key = f"{factor}_encoded"
                if embedding_key in embeddings:
                    if isinstance(embeddings[embedding_key], list):
                        embedding_array = np.array(embeddings[embedding_key])
                    else:
                        embedding_array = embeddings[embedding_key]
                    
                    # L2 norm으로 기여도 계산
                    contribution = np.linalg.norm(embedding_array)
                    contributions[factor] = contribution
                else:
                    contributions[factor] = 0.5  # 기본값
            
            # 가중치 적용
            weighted_score = 0.0
            for factor, contrib in contributions.items():
                weighted_score += contrib * weights.get(factor, 1.0)
            
            # 0-1 범위로 정규화
            normalized_score = min(max(weighted_score / 3.0, 0.0), 1.0)
            
            return normalized_score
            
        except Exception as e:
            print(f"임베딩 기반 점수 계산 오류: {e}")
            return 0.5
    
    def _calculate_weighted_score_simple(self, original_score: float,
                                       weights: Dict[str, float]) -> float:
        """간단한 가중치 적용 (임베딩이 없는 경우)"""
        # 각 요소가 동일하게 기여한다고 가정하고 가중치 적용
        base_contribution = original_score / 3.0
        
        weighted_score = (
            base_contribution * weights.get('user', 1.0) +
            base_contribution * weights.get('lyrics', 1.0) +
            base_contribution * weights.get('audio', 1.0)
        )
        
        return min(max(weighted_score, 0.0), 1.0)
    
    def get_weight_impact_analysis(self, recommendations: List[Dict],
                                 weight_changes: Dict[str, float]) -> Dict:
        """
        가중치 변경이 추천 결과에 미치는 영향 분석
        
        Args:
            recommendations: 원본 추천 결과
            weight_changes: 가중치 변경사항
            
        Returns:
            Dict: 영향 분석 결과
        """
        # 원본 순위
        original_ranking = {rec['title']: i for i, rec in enumerate(recommendations)}
        
        # 가중치 적용 후 재순위화
        reranked = self.apply_user_weights(recommendations, weight_changes)
        new_ranking = {rec['title']: i for i, rec in enumerate(reranked)}
        
        # 순위 변화 분석
        ranking_changes = {}
        significant_changes = []
        
        for title in original_ranking:
            original_rank = original_ranking[title]
            new_rank = new_ranking[title]
            rank_change = original_rank - new_rank  # 양수면 순위 상승
            
            ranking_changes[title] = {
                'original_rank': original_rank + 1,  # 1부터 시작
                'new_rank': new_rank + 1,
                'rank_change': rank_change
            }
            
            # 3순위 이상 변화가 있는 경우 주목할만한 변화로 기록
            if abs(rank_change) >= 3:
                significant_changes.append({
                    'title': title,
                    'change': rank_change,
                    'direction': 'up' if rank_change > 0 else 'down'
                })
        
        # 점수 변화 분석
        score_changes = []
        for i, original_rec in enumerate(recommendations):
            new_rec = next(r for r in reranked if r['title'] == original_rec['title'])
            
            score_change = new_rec['reranked_score'] - original_rec['score']
            score_changes.append({
                'title': original_rec['title'],
                'original_score': original_rec['score'],
                'new_score': new_rec['reranked_score'],
                'score_change': score_change
            })
        
        return {
            'applied_weights': weight_changes,
            'ranking_changes': ranking_changes,
            'significant_changes': significant_changes,
            'score_changes': score_changes,
            'summary': {
                'total_songs': len(recommendations),
                'songs_moved_up': len([c for c in significant_changes if c['direction'] == 'up']),
                'songs_moved_down': len([c for c in significant_changes if c['direction'] == 'down']),
                'avg_score_change': np.mean([sc['score_change'] for sc in score_changes])
            }
        }

class AdaptiveRecommender:
    """적응형 추천 시스템 - 사용자 피드백을 통한 가중치 자동 조절"""
    
    def __init__(self):
        """적응형 추천 시스템 초기화"""
        self.learning_rate = 0.1
        self.user_weight_history = defaultdict(list)
        self.feedback_history = defaultdict(list)
    
    def learn_from_feedback(self, user_id: str, recommendations: List[Dict],
                          feedback_scores: List[float], 
                          current_weights: Dict[str, float]) -> Dict[str, float]:
        """
        사용자 피드백을 통한 가중치 학습
        
        Args:
            user_id: 사용자 ID
            recommendations: 추천 결과 리스트
            feedback_scores: 각 추천에 대한 피드백 점수 (1-5)
            current_weights: 현재 가중치
            
        Returns:
            Dict[str, float]: 조정된 가중치
        """
        if len(recommendations) != len(feedback_scores):
            raise ValueError("추천 수와 피드백 점수 수가 일치하지 않습니다.")
        
        # 피드백 저장
        self.feedback_history[user_id].extend(feedback_scores)
        self.user_weight_history[user_id].append(current_weights.copy())
        
        # 피드백 분석
        avg_feedback = np.mean(feedback_scores)
        
        # 가중치 조정 전략
        if avg_feedback >= 4.0:
            # 높은 만족도 - 현재 가중치 유지 또는 강화
            adjusted_weights = self._reinforce_weights(current_weights)
        elif avg_feedback <= 2.0:
            # 낮은 만족도 - 가중치 재조정
            adjusted_weights = self._adjust_weights_for_poor_feedback(
                recommendations, feedback_scores, current_weights
            )
        else:
            # 보통 만족도 - 미세 조정
            adjusted_weights = self._fine_tune_weights(
                recommendations, feedback_scores, current_weights
            )
        
        return adjusted_weights
    
    def _reinforce_weights(self, current_weights: Dict[str, float]) -> Dict[str, float]:
        """높은 만족도일 때 가중치 강화"""
        adjusted = current_weights.copy()
        
        # 현재 가중치를 약간 강화 (10% 증가, 최대 2.0까지)
        for factor in adjusted:
            adjusted[factor] = min(adjusted[factor] * 1.1, 2.0)
        
        return adjusted
    
    def _adjust_weights_for_poor_feedback(self, recommendations: List[Dict],
                                        feedback_scores: List[float],
                                        current_weights: Dict[str, float]) -> Dict[str, float]:
        """낮은 만족도일 때 가중치 재조정"""
        adjusted = current_weights.copy()
        
        # 가장 낮은 점수를 받은 추천들 분석
        poor_recommendations = [
            rec for i, rec in enumerate(recommendations) 
            if feedback_scores[i] <= 2.0 and 'embeddings' in rec
        ]
        
        if not poor_recommendations:
            # 임베딩 정보가 없으면 기본 조정
            return self._default_weight_adjustment(current_weights)
        
        # 부정적 피드백을 받은 곡들의 특징 분석
        poor_contributions = {'user': [], 'lyrics': [], 'audio': []}
        
        for rec in poor_recommendations:
            embeddings = rec.get('embeddings', {})
            for factor in poor_contributions:
                embedding_key = f"{factor}_encoded"
                if embedding_key in embeddings:
                    if isinstance(embeddings[embedding_key], list):
                        embedding_array = np.array(embeddings[embedding_key])
                    else:
                        embedding_array = embeddings[embedding_key]
                    
                    contribution = np.linalg.norm(embedding_array)
                    poor_contributions[factor].append(contribution)
        
        # 높은 기여도를 보인 요소들의 가중치 감소
        for factor, contributions in poor_contributions.items():
            if contributions:
                avg_contribution = np.mean(contributions)
                if avg_contribution > 0.5:  # 임계값 이상이면 가중치 감소
                    adjusted[factor] = max(adjusted[factor] * 0.8, 0.1)
        
        return adjusted
    
    def _fine_tune_weights(self, recommendations: List[Dict],
                          feedback_scores: List[float],
                          current_weights: Dict[str, float]) -> Dict[str, float]:
        """보통 만족도일 때 미세 조정"""
        adjusted = current_weights.copy()
        
        # 피드백 점수가 높은 곡과 낮은 곡의 특징 비교
        high_score_recs = [rec for i, rec in enumerate(recommendations) if feedback_scores[i] >= 4.0]
        low_score_recs = [rec for i, rec in enumerate(recommendations) if feedback_scores[i] <= 2.0]
        
        if not high_score_recs or not low_score_recs:
            return adjusted
        
        # 높은 점수와 낮은 점수 곡들의 각 요소별 기여도 비교
        for factor in ['user', 'lyrics', 'audio']:
            high_contribs = self._extract_contributions(high_score_recs, factor)
            low_contribs = self._extract_contributions(low_score_recs, factor)
            
            if high_contribs and low_contribs:
                high_avg = np.mean(high_contribs)
                low_avg = np.mean(low_contribs)
                
                # 높은 점수 곡에서 더 기여도가 높았던 요소의 가중치 증가
                if high_avg > low_avg * 1.2:
                    adjusted[factor] = min(adjusted[factor] * 1.05, 2.0)
                elif low_avg > high_avg * 1.2:
                    adjusted[factor] = max(adjusted[factor] * 0.95, 0.1)
        
        return adjusted
    
    def _extract_contributions(self, recommendations: List[Dict], factor: str) -> List[float]:
        """추천 리스트에서 특정 요소의 기여도 추출"""
        contributions = []
        
        for rec in recommendations:
            embeddings = rec.get('embeddings', {})
            embedding_key = f"{factor}_encoded"
            
            if embedding_key in embeddings:
                if isinstance(embeddings[embedding_key], list):
                    embedding_array = np.array(embeddings[embedding_key])
                else:
                    embedding_array = embeddings[embedding_key]
                
                contribution = np.linalg.norm(embedding_array)
                contributions.append(contribution)
        
        return contributions
    
    def _default_weight_adjustment(self, current_weights: Dict[str, float]) -> Dict[str, float]:
        """기본 가중치 조정 (임베딩 정보가 없을 때)"""
        adjusted = current_weights.copy()
        
        # 모든 가중치를 기본값 쪽으로 살짝 이동
        for factor in adjusted:
            if adjusted[factor] > 1.0:
                adjusted[factor] = max(adjusted[factor] * 0.95, 1.0)
            else:
                adjusted[factor] = min(adjusted[factor] * 1.05, 1.0)
        
        return adjusted
    
    def get_personalized_weights(self, user_id: str, 
                               base_weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        """
        사용자 맞춤 가중치 추천
        
        Args:
            user_id: 사용자 ID
            base_weights: 기본 가중치 (None이면 기본값 사용)
            
        Returns:
            Dict[str, float]: 개인화된 가중치
        """
        if base_weights is None:
            base_weights = {'user': 1.0, 'lyrics': 1.0, 'audio': 1.0}
        
        # 사용자의 과거 가중치 이력이 있으면 활용
        if user_id in self.user_weight_history and self.user_weight_history[user_id]:
            # 최근 피드백이 좋았던 가중치 사용
            weight_history = self.user_weight_history[user_id]
            feedback_history = self.feedback_history[user_id]
            
            if len(feedback_history) >= len(weight_history):
                # 각 가중치 설정의 평균 피드백 계산
                weight_performance = []
                
                for i, weights in enumerate(weight_history):
                    # 해당 가중치 사용 이후의 피드백들 평균
                    start_idx = i * len(weight_history)
                    end_idx = min(start_idx + len(weight_history), len(feedback_history))
                    
                    if start_idx < len(feedback_history):
                        avg_feedback = np.mean(feedback_history[start_idx:end_idx])
                        weight_performance.append((weights, avg_feedback))
                
                # 가장 좋은 성과를 낸 가중치 반환
                if weight_performance:
                    best_weights, _ = max(weight_performance, key=lambda x: x[1])
                    return best_weights
        
        return base_weights

class RecommendationOptimizer:
    """추천 최적화 도구"""
    
    def __init__(self):
        """최적화 도구 초기화"""
        self.reranker = RecommendationReranker()
        self.adaptive_recommender = AdaptiveRecommender()
    
    def optimize_recommendations(self, user_id: str, 
                               recommendations: List[Dict],
                               user_preferences: Dict,
                               feedback_history: Optional[List] = None) -> Dict:
        """
        사용자 선호도와 피드백을 기반으로 추천 최적화
        
        Args:
            user_id: 사용자 ID
            recommendations: 원본 추천 결과
            user_preferences: 사용자 선호도 설정
            feedback_history: 과거 피드백 이력
            
        Returns:
            Dict: 최적화된 추천 결과와 분석 정보
        """
        result = {
            'original_recommendations': recommendations,
            'optimized_recommendations': [],
            'applied_optimizations': [],
            'weight_analysis': {},
            'personalization_info': {}
        }
        
        # 1. 개인화된 기본 가중치 계산
        base_weights = self.adaptive_recommender.get_personalized_weights(user_id)
        result['personalization_info']['base_weights'] = base_weights
        
        # 2. 사용자 선호도 반영
        user_weights = user_preferences.get('weights', base_weights)
        
        # 3. 가중치 적용하여 재순위화
        reranked_recs = self.reranker.apply_user_weights(recommendations, user_weights)
        result['optimized_recommendations'] = reranked_recs
        result['applied_optimizations'].append('weight_reranking')
        
        # 4. 가중치 영향 분석
        impact_analysis = self.reranker.get_weight_impact_analysis(recommendations, user_weights)
        result['weight_analysis'] = impact_analysis
        
        # 5. 다양성 최적화 (선택적)
        if user_preferences.get('enable_diversity', False):
            diversified_recs = self._apply_diversity_optimization(
                reranked_recs, 
                user_preferences.get('diversity_factor', 0.3)
            )
            result['optimized_recommendations'] = diversified_recs
            result['applied_optimizations'].append('diversity_optimization')
        
        # 6. 필터링 적용 (선택적)
        filters = user_preferences.get('filters', {})
        if filters:
            filtered_recs = self._apply_filters(result['optimized_recommendations'], filters)
            result['optimized_recommendations'] = filtered_recs
            result['applied_optimizations'].append('filtering')
        
        return result
    
    def _apply_diversity_optimization(self, recommendations: List[Dict], 
                                    diversity_factor: float) -> List[Dict]:
        """다양성 최적화 적용"""
        if not recommendations:
            return recommendations
        
        # 간단한 다양성 알고리즘: 아티스트 중복 제거 및 점수 조정
        seen_artists = set()
        diversified = []
        
        for rec in recommendations:
            artist = rec.get('artist', '')
            
            if artist not in seen_artists:
                # 새로운 아티스트의 곡은 그대로 추가
                diversified.append(rec)
                seen_artists.add(artist)
            else:
                # 같은 아티스트의 곡은 점수에 페널티 적용
                penalized_rec = rec.copy()
                penalty = diversity_factor * len([a for a in seen_artists if a == artist])
                penalized_rec['score'] *= (1.0 - penalty)
                penalized_rec['diversity_penalty'] = penalty
                diversified.append(penalized_rec)
        
        # 조정된 점수로 재정렬
        diversified.sort(key=lambda x: x['score'], reverse=True)
        
        return diversified
    
    def _apply_filters(self, recommendations: List[Dict], filters: Dict) -> List[Dict]:
        """필터 적용"""
        filtered = recommendations.copy()
        
        # 최소 점수 필터
        min_score = filters.get('min_score')
        if min_score is not None:
            filtered = [rec for rec in filtered if rec['score'] >= min_score]
        
        # 아티스트 필터 (제외할 아티스트)
        excluded_artists = filters.get('excluded_artists', [])
        if excluded_artists:
            filtered = [rec for rec in filtered 
                       if rec.get('artist', '').lower() not in 
                       [artist.lower() for artist in excluded_artists]]
        
        # 장르 필터 (포함할 장르)
        included_genres = filters.get('included_genres', [])
        if included_genres:
            # 실제 구현에서는 곡의 장르 정보가 필요
            # 여기서는 간단히 처리
            pass
        
        return filtered

# 유틸리티 함수들
def create_weight_presets() -> Dict[str, Dict[str, float]]:
    """사전 정의된 가중치 프리셋"""
    return {
        'balanced': {'user': 1.0, 'lyrics': 1.0, 'audio': 1.0},
        'personal_focused': {'user': 1.5, 'lyrics': 0.8, 'audio': 0.7},
        'lyrics_focused': {'user': 0.7, 'lyrics': 1.5, 'audio': 0.8},
        'audio_focused': {'user': 0.7, 'lyrics': 0.8, 'audio': 1.5},
        'discovery': {'user': 0.5, 'lyrics': 1.2, 'audio': 1.3},
        'comfort_zone': {'user': 1.8, 'lyrics': 0.6, 'audio': 0.6}
    }

def suggest_weight_adjustments(current_weights: Dict[str, float],
                             user_feedback: str) -> Dict[str, float]:
    """
    사용자 피드백 텍스트를 기반으로 가중치 조정 제안
    
    Args:
        current_weights: 현재 가중치
        user_feedback: 사용자 피드백 ("더 익숙한 곡", "새로운 스타일", 등)
        
    Returns:
        Dict[str, float]: 조정된 가중치
    """
    adjusted = current_weights.copy()
    feedback_lower = user_feedback.lower()
    
    # 간단한 키워드 기반 조정
    if any(word in feedback_lower for word in ['익숙한', '좋아하는', '취향']):
        adjusted['user'] = min(adjusted['user'] * 1.2, 2.0)
    
    if any(word in feedback_lower for word in ['가사', '노랫말', '메시지']):
        adjusted['lyrics'] = min(adjusted['lyrics'] * 1.2, 2.0)
    
    if any(word in feedback_lower for word in ['리듬', '비트', '템포', '멜로디']):
        adjusted['audio'] = min(adjusted['audio'] * 1.2, 2.0)
    
    if any(word in feedback_lower for word in ['새로운', '다른', '변화']):
        adjusted['user'] = max(adjusted['user'] * 0.8, 0.1)
    
    return adjusted

# 사용 예시 및 테스트 코드
if __name__ == "__main__":
    print("=== 재추천 시스템 테스트 ===")
    
    # 테스트용 추천 결과
    test_recommendations = [
        {
            'artist': 'BTS', 'title': 'Dynamite', 'score': 0.92,
            'embeddings': {
                'user_encoded': np.random.randn(64).tolist(),
                'lyrics_encoded': np.random.randn(64).tolist(),
                'audio_encoded': np.random.randn(64).tolist()
            }
        },
        {
            'artist': 'IU', 'title': 'Through the Night', 'score': 0.87,
            'embeddings': {
                'user_encoded': np.random.randn(64).tolist(),
                'lyrics_encoded': np.random.randn(64).tolist(),
                'audio_encoded': np.random.randn(64).tolist()
            }
        },
        {
            'artist': 'NewJeans', 'title': 'Attention', 'score': 0.84,
            'embeddings': {
                'user_encoded': np.random.randn(64).tolist(),
                'lyrics_encoded': np.random.randn(64).tolist(),
                'audio_encoded': np.random.randn(64).tolist()
            }
        }
    ]
    
    # 재순위화 테스트
    reranker = RecommendationReranker()
    
    print("1. 기본 추천 결과:")
    for i, rec in enumerate(test_recommendations):
        print(f"  {i+1}. {rec['artist']} - {rec['title']} (점수: {rec['score']:.3f})")
    
    # 사용자 가중치 적용
    user_weights = {'user': 0.5, 'lyrics': 1.5, 'audio': 1.0}
    reranked = reranker.apply_user_weights(test_recommendations, user_weights)
    
    print(f"\n2. 가중치 적용 후 ({user_weights}):")
    for i, rec in enumerate(reranked):
        print(f"  {i+1}. {rec['artist']} - {rec['title']} (점수: {rec['reranked_score']:.3f})")
    
    # 영향 분석
    impact = reranker.get_weight_impact_analysis(test_recommendations, user_weights)
    print(f"\n3. 영향 분석:")
    print(f"  주목할만한 변화: {len(impact['significant_changes'])}개")
    for change in impact['significant_changes']:
        direction = "상승" if change['direction'] == 'up' else "하락"
        print(f"    {change['title']}: {abs(change['change'])}순위 {direction}")
    
    # 적응형 추천 테스트
    adaptive = AdaptiveRecommender()
    feedback_scores = [4.5, 3.0, 4.0]  # 각 추천에 대한 피드백
    
    learned_weights = adaptive.learn_from_feedback(
        'test_user', test_recommendations, feedback_scores, user_weights
    )
    
    print(f"\n4. 피드백 학습 결과:")
    print(f"  기존 가중치: {user_weights}")
    print(f"  학습된 가중치: {learned_weights}")
    
    # 가중치 프리셋 테스트
    presets = create_weight_presets()
    print(f"\n5. 가중치 프리셋:")
    for name, weights in presets.items():
        print(f"  {name}: {weights}")
    
    print("\n=== 테스트 완료 ===")