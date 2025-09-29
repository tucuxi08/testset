"""
Lyrics API를 사용하여 가사 데이터를 수집하는 모듈 (Musixmatch에서 변경)
lyrics.ovh API와 대체 API들을 통한 가사 수집 시스템
"""

import requests
import json
import time
import os
from typing import Dict, Optional, List
import sqlite3
from pathlib import Path
import re
from urllib.parse import quote

class LyricsCollector:
    def __init__(self, db_path: str = "data/lyrics_cache.db"):
        """
        Lyrics API를 사용하여 가사를 수집하는 클래스 (API 키 불필요)
        
        Args:
            db_path (str): 가사 캐시를 저장할 SQLite DB 경로
        """
        self.db_path = db_path
        
        # 🔄 변경사항: 여러 가사 API 엔드포인트 지원
        self.api_endpoints = [
            {
                'name': 'lyrics.ovh',
                'url': 'https://api.lyrics.ovh/v1/{artist}/{title}',
                'method': 'GET',
                'response_key': 'lyrics'
            },
            {
                'name': 'lyrist',
                'url': 'https://lyrist.vercel.app/api/{artist}/{title}',
                'method': 'GET', 
                'response_key': 'lyrics'
            },
            {
                'name': 'lyrics-api',
                'url': 'https://some-random-api.com/lyrics?title={title}',
                'method': 'GET',
                'response_key': 'lyrics'
            }
        ]
        
        self.setup_database()
    
    def setup_database(self):
        """가사 캐시용 SQLite 데이터베이스 초기화"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 🔄 변경사항: 테이블 구조 개선 (API 소스, 품질 점수 추가)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS lyrics_cache (
                track_id TEXT PRIMARY KEY,
                artist TEXT,
                title TEXT,
                lyrics TEXT,
                language TEXT,
                api_source TEXT,           -- 어느 API에서 가져왔는지
                quality_score REAL,       -- 가사 품질 점수 (0-1)
                word_count INTEGER,       -- 단어 수
                has_korean BOOLEAN,       -- 한국어 포함 여부
                has_english BOOLEAN,      -- 영어 포함 여부
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def clean_lyrics_text(self, lyrics: str) -> str:
        """
        가사 텍스트 정리 및 품질 향상
        
        Args:
            lyrics (str): 원본 가사
            
        Returns:
            str: 정리된 가사
        """
        if not lyrics:
            return ""
        
        # HTML 태그 제거
        lyrics = re.sub(r'<[^>]+>', '', lyrics)
        
        # 불필요한 메타데이터 제거
        patterns_to_remove = [
            r'\[.*?\]',  # [Verse 1], [Chorus] 등
            r'\(.*?\)',  # (Repeat) 등
            r'Lyrics.*?:',  # Lyrics by: 등
            r'Written.*?:',  # Written by: 등
            r'©.*',  # 저작권 표시
            r'℗.*',  # 음반 저작권
        ]
        
        for pattern in patterns_to_remove:
            lyrics = re.sub(pattern, '', lyrics, flags=re.IGNORECASE)
        
        # 여러 줄바꿈을 하나로
        lyrics = re.sub(r'\n+', '\n', lyrics)
        
        # 앞뒤 공백 제거
        lyrics = lyrics.strip()
        
        return lyrics
    
    def calculate_lyrics_quality(self, lyrics: str) -> Dict[str, any]:
        """
        🔄 신규 추가: 가사 품질 분석
        
        Args:
            lyrics (str): 가사 텍스트
            
        Returns:
            Dict: 품질 분석 결과
        """
        if not lyrics:
            return {
                'quality_score': 0.0,
                'word_count': 0,
                'has_korean': False,
                'has_english': False,
                'language': 'unknown'
            }
        
        # 단어 수 계산
        words = re.findall(r'\b\w+\b', lyrics)
        word_count = len(words)
        
        # 언어 감지
        korean_chars = len(re.findall(r'[가-힣]', lyrics))
        english_chars = len(re.findall(r'[a-zA-Z]', lyrics))
        total_chars = len(lyrics)
        
        has_korean = korean_chars > 0
        has_english = english_chars > 0
        
        # 주 언어 판정
        if korean_chars > english_chars:
            language = 'korean'
        elif english_chars > korean_chars:
            language = 'english'
        elif has_korean and has_english:
            language = 'mixed'
        else:
            language = 'unknown'
        
        # 품질 점수 계산 (0-1)
        quality_score = 0.0
        
        # 길이 점수 (10-500 단어가 적정)
        if 10 <= word_count <= 500:
            quality_score += 0.4
        elif 5 <= word_count < 10 or 500 < word_count <= 1000:
            quality_score += 0.2
        
        # 구조 점수 (줄바꿈이 적절히 있는지)
        lines = lyrics.split('\n')
        if 3 <= len(lines) <= 50:
            quality_score += 0.3
        
        # 내용 점수 (특수문자가 너무 많지 않은지)
        special_chars = len(re.findall(r'[^가-힣a-zA-Z0-9\s\n.,!?\-\'"]', lyrics))
        if special_chars / total_chars < 0.1:  # 특수문자가 10% 미만
            quality_score += 0.3
        
        return {
            'quality_score': min(quality_score, 1.0),
            'word_count': word_count,
            'has_korean': has_korean,
            'has_english': has_english,
            'language': language
        }
    
    def fetch_lyrics_from_api(self, artist: str, title: str, api_config: Dict) -> Optional[str]:
        """
        특정 API에서 가사 가져오기
        
        Args:
            artist (str): 아티스트명
            title (str): 곡 제목
            api_config (Dict): API 설정
            
        Returns:
            Optional[str]: 가사 텍스트 또는 None
        """
        try:
            # URL 인코딩
            encoded_artist = quote(artist)
            encoded_title = quote(title)
            
            # API별 URL 형식에 맞게 요청 URL 구성
            if 'artist' in api_config['url'] and 'title' in api_config['url']:
                url = api_config['url'].format(artist=encoded_artist, title=encoded_title)
            else:
                url = api_config['url'].format(title=encoded_title)
            
            print(f"API 요청: {api_config['name']} - {url}")
            
            # API 요청
            response = requests.get(url, timeout=10, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            response.raise_for_status()
            
            data = response.json()
            
            # API 응답에서 가사 추출
            lyrics = data.get(api_config['response_key'])
            
            if lyrics and isinstance(lyrics, str) and len(lyrics.strip()) > 0:
                return lyrics.strip()
            
            return None
            
        except requests.RequestException as e:
            print(f"API 요청 실패 ({api_config['name']}): {e}")
            return None
        except (KeyError, ValueError) as e:
            print(f"응답 파싱 실패 ({api_config['name']}): {e}")
            return None
    
    def get_cached_lyrics(self, artist: str, title: str) -> Optional[Dict]:
        """
        🔄 변경사항: 캐시된 가사와 품질 정보 함께 반환
        
        Args:
            artist (str): 아티스트명
            title (str): 곡 제목
            
        Returns:
            Optional[Dict]: 캐시된 가사 정보 또는 None
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT lyrics, api_source, quality_score, word_count, 
                   has_korean, has_english, language
            FROM lyrics_cache 
            WHERE LOWER(artist) = LOWER(?) AND LOWER(title) = LOWER(?)
        ''', (artist, title))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                'lyrics': result[0],
                'api_source': result[1],
                'quality_score': result[2],
                'word_count': result[3],
                'has_korean': result[4],
                'has_english': result[5],
                'language': result[6]
            }
        
        return None
    
    def cache_lyrics(self, artist: str, title: str, lyrics: str, 
                    api_source: str, quality_info: Dict):
        """
        🔄 변경사항: 품질 정보와 함께 가사 캐시 저장
        
        Args:
            artist (str): 아티스트명
            title (str): 곡 제목
            lyrics (str): 가사 텍스트
            api_source (str): API 소스명
            quality_info (Dict): 품질 분석 정보
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        track_id = f"{artist}_{title}".replace(" ", "_")
        
        cursor.execute('''
            INSERT OR REPLACE INTO lyrics_cache 
            (track_id, artist, title, lyrics, language, api_source, 
             quality_score, word_count, has_korean, has_english, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (
            track_id, artist, title, lyrics,
            quality_info['language'], api_source,
            quality_info['quality_score'], quality_info['word_count'],
            quality_info['has_korean'], quality_info['has_english']
        ))
        
        conn.commit()
        conn.close()
    
    def fetch_lyrics_for_song(self, artist: str, title: str, use_cache: bool = True) -> Optional[Dict]:
        """
        🔄 변경사항: 여러 API를 시도하며 가사 수집, 품질 정보 포함 반환
        
        Args:
            artist (str): 아티스트명
            title (str): 곡 제목
            use_cache (bool): 캐시 사용 여부
            
        Returns:
            Optional[Dict]: 가사 정보 딕셔너리 또는 None
        """
        # 1. 캐시 확인
        if use_cache:
            cached_result = self.get_cached_lyrics(artist, title)
            if cached_result:
                print(f"캐시에서 가사 발견: {artist} - {title} (품질: {cached_result['quality_score']:.2f})")
                return cached_result
        
        print(f"API에서 가사 검색: {artist} - {title}")
        
        # 2. 여러 API를 순차적으로 시도
        for api_config in self.api_endpoints:
            lyrics = self.fetch_lyrics_from_api(artist, title, api_config)
            
            if lyrics:
                # 가사 정리
                cleaned_lyrics = self.clean_lyrics_text(lyrics)
                
                if not cleaned_lyrics or len(cleaned_lyrics) < 10:
                    continue
                
                # 품질 분석
                quality_info = self.calculate_lyrics_quality(cleaned_lyrics)
                
                # 품질이 너무 낮으면 다음 API 시도
                if quality_info['quality_score'] < 0.3:
                    print(f"가사 품질 낮음 ({api_config['name']}): {quality_info['quality_score']:.2f}")
                    continue
                
                # 캐시에 저장
                self.cache_lyrics(artist, title, cleaned_lyrics, api_config['name'], quality_info)
                
                print(f"가사 수집 성공: {artist} - {title} (API: {api_config['name']}, 품질: {quality_info['quality_score']:.2f})")
                
                result = {
                    'lyrics': cleaned_lyrics,
                    'api_source': api_config['name'],
                    **quality_info
                }
                
                # API 호출 제한을 위한 지연
                time.sleep(0.5)
                
                return result
        
        print(f"가사를 찾을 수 없습니다: {artist} - {title}")
        return None
    
    def batch_fetch_lyrics(self, songs: List[tuple], use_cache: bool = True) -> Dict[str, Dict]:
        """
        🔄 변경사항: 품질 정보를 포함한 배치 가사 수집
        
        Args:
            songs (List[tuple]): (artist, title) 튜플 리스트
            use_cache (bool): 캐시 사용 여부
            
        Returns:
            Dict[str, Dict]: {song_key: lyrics_info} 딕셔너리
        """
        results = {}
        
        for i, (artist, title) in enumerate(songs):
            print(f"진행률: {i+1}/{len(songs)} - {artist} - {title}")
            
            song_key = f"{artist}_{title}".replace(" ", "_")
            lyrics_info = self.fetch_lyrics_for_song(artist, title, use_cache)
            
            if lyrics_info:
                results[song_key] = lyrics_info
            
            # API 호출 제한을 위한 지연
            time.sleep(1)
        
        return results
    
    def get_lyrics_statistics(self) -> Dict:
        """
        🔄 신규 추가: 캐시된 가사들의 통계 정보
        
        Returns:
            Dict: 가사 통계 정보
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 전체 통계
        cursor.execute('''
            SELECT 
                COUNT(*) as total_count,
                AVG(quality_score) as avg_quality,
                AVG(word_count) as avg_word_count,
                SUM(has_korean) as korean_count,
                SUM(has_english) as english_count
            FROM lyrics_cache
        ''')
        
        stats = cursor.fetchone()
        
        # API별 통계
        cursor.execute('''
            SELECT api_source, COUNT(*), AVG(quality_score)
            FROM lyrics_cache
            GROUP BY api_source
        ''')
        
        api_stats = cursor.fetchall()
        
        # 언어별 통계
        cursor.execute('''
            SELECT language, COUNT(*)
            FROM lyrics_cache
            GROUP BY language
        ''')
        
        language_stats = cursor.fetchall()
        
        conn.close()
        
        return {
            'total_lyrics': stats[0] if stats[0] else 0,
            'average_quality': stats[1] if stats[1] else 0,
            'average_word_count': stats[2] if stats[2] else 0,
            'korean_lyrics': stats[3] if stats[3] else 0,
            'english_lyrics': stats[4] if stats[4] else 0,
            'api_breakdown': {api: {'count': count, 'avg_quality': quality} 
                            for api, count, quality in api_stats},
            'language_breakdown': {lang: count for lang, count in language_stats}
        }
    
    def export_to_json(self, output_path: str = "data/lyrics_data.json"):
        """
        🔄 변경사항: 품질 정보 포함하여 JSON 내보내기
        
        Args:
            output_path (str): 출력 파일 경로
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM lyrics_cache')
        rows = cursor.fetchall()
        
        # 컬럼명 가져오기
        column_names = [description[0] for description in cursor.description]
        
        # 딕셔너리 리스트로 변환
        data = []
        for row in rows:
            row_dict = dict(zip(column_names, row))
            # Boolean 값 변환
            row_dict['has_korean'] = bool(row_dict['has_korean'])
            row_dict['has_english'] = bool(row_dict['has_english'])
            data.append(row_dict)
        
        # JSON 파일로 저장
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"가사 데이터가 {output_path}에 저장되었습니다. (총 {len(data)}곡)")
        
        conn.close()
        
        return data

# 사용 예시 및 테스트 코드
if __name__ == "__main__":
    # 🔄 변경사항: API 키 불필요
    collector = LyricsCollector()
    
    # 테스트용 곡 리스트
    test_songs = [
        ("BTS", "Dynamite"),
        ("IU", "Through the Night"),
        ("NewJeans", "Attention"),
        ("BLACKPINK", "DDU-DU DDU-DU"),
        ("Ed Sheeran", "Shape of You"),
        ("Taylor Swift", "Anti-Hero")
    ]
    
    # 가사 수집 실행
    print("=== 가사 수집 시작 (Lyrics API 사용) ===")
    results = collector.batch_fetch_lyrics(test_songs)
    
    # 결과 출력
    print(f"\n=== 수집 완료: {len(results)}곡 ===")
    for song_key, lyrics_info in results.items():
        print(f"\n{song_key}:")
        print(f"  가사 길이: {len(lyrics_info['lyrics'])} 문자")
        print(f"  품질 점수: {lyrics_info['quality_score']:.2f}")
        print(f"  단어 수: {lyrics_info['word_count']}")
        print(f"  언어: {lyrics_info['language']}")
        print(f"  API 소스: {lyrics_info['api_source']}")
        print(f"  미리보기: {lyrics_info['lyrics'][:100]}...")
    
    # 통계 정보 출력
    print("\n=== 가사 수집 통계 ===")
    stats = collector.get_lyrics_statistics()
    print(f"총 가사 수: {stats['total_lyrics']}")
    print(f"평균 품질: {stats['average_quality']:.2f}")
    print(f"평균 단어 수: {stats['average_word_count']:.1f}")
    print(f"한국어 가사: {stats['korean_lyrics']}곡")
    print(f"영어 가사: {stats['english_lyrics']}곡")
    
    print("\nAPI별 성능:")
    for api, info in stats['api_breakdown'].items():
        print(f"  {api}: {info['count']}곡 (평균 품질: {info['avg_quality']:.2f})")
    
    # JSON으로 내보내기
    collector.export_to_json()
    
    print("\n=== 테스트 완료 ===")