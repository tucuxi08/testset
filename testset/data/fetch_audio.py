"""
Spotify API를 사용하여 오디오 특징 데이터를 수집하는 모듈
"""

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import json
import sqlite3
import os
import time
from typing import Dict, Optional, List, Tuple
import pandas as pd


class SpotifyAudioCollector:
    def __init__(self, client_id: str, client_secret: str, db_path: str = "data/audio_features_cache.db"):
        """
        Spotify API를 사용하여 오디오 특징을 수집하는 클래스

        Args:
            client_id (str): Spotify Client ID
            client_secret (str): Spotify Client Secret
            db_path (str): 오디오 특징 캐시를 저장할 SQLite DB 경로
        """
        self.client_credentials_manager = SpotifyClientCredentials(
            client_id=client_id,
            client_secret=client_secret
        )
        self.sp = spotipy.Spotify(client_credentials_manager=self.client_credentials_manager)
        self.db_path = db_path
        self.setup_database()

    def setup_database(self):
        """오디오 특징 캐시용 SQLite 데이터베이스 초기화"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS audio_features_cache (
                track_id TEXT PRIMARY KEY,
                artist TEXT,
                title TEXT,
                spotify_id TEXT UNIQUE,
                danceability REAL,
                energy REAL,
                key INTEGER,
                loudness REAL,
                mode INTEGER,
                speechiness REAL,
                acousticness REAL,
                instrumentalness REAL,
                liveness REAL,
                valence REAL,
                tempo REAL,
                duration_ms INTEGER,
                time_signature INTEGER,
                popularity INTEGER,
                preview_url TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        conn.commit()
        conn.close()

    def search_track_on_spotify(self, artist: str, title: str, limit: int = 1) -> Optional[Dict]:
        """Spotify에서 트랙 검색"""
        try:
            queries = [
                f'track:"{title}" artist:"{artist}"',
                f'{title} {artist}',
                f'"{title}" "{artist}"'
            ]

            for query in queries:
                results = self.sp.search(q=query, type='track', limit=limit, market='KR')

                if results['tracks']['items']:
                    track = max(results['tracks']['items'],
                                key=lambda x: x['popularity'])

                    # 아티스트명 유사도 체크
                    track_artists = [a['name'].lower() for a in track['artists']]
                    if any(artist.lower() in ta for ta in track_artists):
                        return track
            return None

        except Exception as e:
            print(f"Spotify 트랙 검색 중 오류: {e}")
            return None

    def get_audio_features(self, spotify_id: str) -> Optional[Dict]:
        """Spotify 트랙 ID로 오디오 특징 가져오기"""
        try:
            features = self.sp.audio_features(spotify_id)
            return features[0] if features and features[0] else None

        except Exception as e:
            print(f"오디오 특징 가져오기 중 오류: {e}")
            return None

    def get_track_info(self, spotify_id: str) -> Optional[Dict]:
        """트랙 기본 정보 가져오기"""
        try:
            track = self.sp.track(spotify_id)
            return {
                'popularity': track['popularity'],
                'preview_url': track['preview_url'],
                'explicit': track['explicit'],
                'album': track['album']['name'],
                'release_date': track['album']['release_date']
            }

        except Exception as e:
            print(f"트랙 정보 가져오기 중 오류: {e}")
            return None

    def get_cached_features(self, artist: str, title: str) -> Optional[Dict]:
        """캐시된 오디오 특징 확인"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM audio_features_cache 
            WHERE LOWER(artist) = LOWER(?) AND LOWER(title) = LOWER(?)
        ''', (artist, title))

        result = cursor.fetchone()
        if result:
            columns = [desc[0] for desc in cursor.description]
            row = dict(zip(columns, result))
            conn.close()
            return row

        conn.close()
        return None

    def cache_audio_features(self, artist: str, title: str, spotify_id: str,
                             audio_features: Dict, track_info: Dict):
        """오디오 특징을 캐시에 저장"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        track_id = f"{artist}_{title}".replace(" ", "_")

        cursor.execute('''
            INSERT OR REPLACE INTO audio_features_cache 
            (track_id, artist, title, spotify_id, danceability, energy, key, loudness,
             mode, speechiness, acousticness, instrumentalness, liveness, valence,
             tempo, duration_ms, time_signature, popularity, preview_url)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            track_id, artist, title, spotify_id,
            audio_features.get('danceability'),
            audio_features.get('energy'),
            audio_features.get('key'),
            audio_features.get('loudness'),
            audio_features.get('mode'),
            audio_features.get('speechiness'),
            audio_features.get('acousticness'),
            audio_features.get('instrumentalness'),
            audio_features.get('liveness'),
            audio_features.get('valence'),
            audio_features.get('tempo'),
            audio_features.get('duration_ms'),
            audio_features.get('time_signature'),
            track_info.get('popularity'),
            track_info.get('preview_url')
        ))

        conn.commit()
        conn.close()

    def fetch_audio_features_for_song(self, artist: str, title: str, use_cache: bool = True) -> Optional[Dict]:
        """특정 곡의 오디오 특징 가져오기"""
        if use_cache:
            cached_features = self.get_cached_features(artist, title)
            if cached_features:
                print(f"캐시에서 오디오 특징 발견: {artist} - {title}")
                return cached_features

        print(f"Spotify에서 트랙 검색: {artist} - {title}")
        track = self.search_track_on_spotify(artist, title)

        if not track:
            print(f"트랙을 찾을 수 없습니다: {artist} - {title}")
            return None

        spotify_id = track['id']
        audio_features = self.get_audio_features(spotify_id)
        if not audio_features:
            print(f"오디오 특징을 찾을 수 없습니다: {artist} - {title}")
            return None

        track_info = self.get_track_info(spotify_id) or {'popularity': 0, 'preview_url': None}

        self.cache_audio_features(artist, title, spotify_id, audio_features, track_info)
        print(f"오디오 특징 수집 완료: {artist} - {title}")

        time.sleep(0.1)

        combined_features = {
            'track_id': f"{artist}_{title}".replace(" ", "_"),
            'artist': artist,
            'title': title,
            'spotify_id': spotify_id,
            **audio_features,
            **track_info
        }
        return combined_features

    def batch_fetch_audio_features(self, songs: List[Tuple[str, str]], use_cache: bool = True) -> Dict[str, Dict]:
        """여러 곡의 오디오 특징 일괄 수집"""
        results = {}

        for i, (artist, title) in enumerate(songs):
            print(f"진행률: {i+1}/{len(songs)} - {artist} - {title}")
            song_key = f"{artist}_{title}".replace(" ", "_")
            features = self.fetch_audio_features_for_song(artist, title, use_cache)

            if features:
                results[song_key] = features

            time.sleep(0.2)

        return results

    def get_feature_statistics(self) -> Dict:
        """수집된 오디오 특징들의 통계 정보 반환"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query('SELECT * FROM audio_features_cache', conn)
        conn.close()

        if df.empty:
            return {}

        numeric_features = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness', 'valence',
            'tempo', 'duration_ms', 'popularity'
        ]

        stats = {}
        for feature in numeric_features:
            if feature in df.columns and df[feature].notna().sum() > 0:
                stats[feature] = {
                    'mean': float(df[feature].mean()),
                    'std': float(df[feature].std()),
                    'min': float(df[feature].min()),
                    'max': float(df[feature].max()),
                    'count': int(df[feature].count())
                }

        return stats

    def export_to_json(self, output_path: str = "data/audio_features_data.json"):
        """캐시된 오디오 특징 데이터를 JSON으로 내보내기"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('SELECT * FROM audio_features_cache')
        rows = cursor.fetchall()

        column_names = [description[0] for description in cursor.description]

        data = []
        for row in rows:
            row_dict = dict(zip(column_names, row))
            for key, value in row_dict.items():
                if value is None and key not in ['preview_url', 'created_at']:
                    row_dict[key] = 0
            data.append(row_dict)

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"오디오 특징 데이터가 {output_path}에 저장되었습니다. (총 {len(data)}곡)")

        conn.close()
        return data


# 실행 진입점
if __name__ == "__main__":
    from utils.config import SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET

    collector = SpotifyAudioCollector(
        client_id=SPOTIFY_CLIENT_ID,
        client_secret=SPOTIFY_CLIENT_SECRET
    )

    test_songs = [
        ("BTS", "Dynamite"),
        ("IU", "Through the Night"),
        ("NewJeans", "Attention"),
        ("BLACKPINK", "DDU-DU DDU-DU"),
        ("Ed Sheeran", "Shape of You"),
        ("Taylor Swift", "Anti-Hero"),
        ("Adele", "Easy On Me")
    ]

    print("=== 오디오 특징 수집 시작 ===")
    results = collector.batch_fetch_audio_features(test_songs)

    print(f"\n=== 수집 완료: {len(results)}곡 ===")
    for song_key, features in results.items():
        print(f"\n{song_key}:")
        print(f"  Danceability: {features.get('danceability', 'N/A')}")
        print(f"  Energy: {features.get('energy', 'N/A')}")
        print(f"  Valence: {features.get('valence', 'N/A')}")
        print(f"  Tempo: {features.get('tempo', 'N/A')}")
        print(f"  Popularity: {features.get('popularity', 'N/A')}")

    print("\n=== 오디오 특징 통계 ===")
    stats = collector.get_feature_statistics()
    for feature, stat in stats.items():
        print(f"{feature}: 평균={stat['mean']:.3f}, 표준편차={stat['std']:.3f}")

    collector.export_to_json()
