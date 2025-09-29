"""
사용자 데이터베이스 관리 모듈 (SQLite 기반)
회원가입, 로그인, 좋아요 곡 관리 기능 제공
"""

import sqlite3
import bcrypt
import json
import os
from typing import Optional, List, Dict, Tuple
from datetime import datetime
import uuid

class UserDatabase:
    def __init__(self, db_path: str = "data/users.db"):
        """
        사용자 데이터베이스 관리 클래스
        
        Args:
            db_path (str): SQLite 데이터베이스 파일 경로
        """
        self.db_path = db_path
        self.setup_database()
    
    def setup_database(self):
        """사용자 및 관련 테이블 초기화"""
        # 디렉토리 생성
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 사용자 테이블 생성
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP,
                is_active BOOLEAN DEFAULT 1
            )
        ''')
        
        # 사용자 프로필 테이블 (선호도 정보)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                age_group TEXT,
                preferred_genres TEXT,  -- JSON 배열로 저장
                preferred_languages TEXT,  -- JSON 배열로 저장
                listening_time_preference TEXT,  -- morning, afternoon, evening, night
                activity_preference TEXT,  -- workout, study, relax, party
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id)
            )
        ''')
        
        # 좋아요 곡 테이블
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS liked_tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                artist TEXT NOT NULL,
                title TEXT NOT NULL,
                spotify_id TEXT,
                rating INTEGER DEFAULT 5,  -- 1-5 점수
                liked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id),
                UNIQUE(user_id, artist, title)
            )
        ''')
        
        # 추천 이력 테이블
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recommendation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                seed_artist TEXT NOT NULL,
                seed_title TEXT NOT NULL,
                recommended_tracks TEXT,  -- JSON 배열로 저장
                user_weights TEXT,  -- JSON 객체로 저장 (user, lyrics, audio 가중치)
                feedback_score REAL,  -- 사용자 피드백 점수 (1-5)
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id)
            )
        ''')
        
        # 인덱스 생성 (성능 향상)
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_liked_tracks_user ON liked_tracks(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_recommendation_history_user ON recommendation_history(user_id)')
        
        conn.commit()
        conn.close()
    
    def hash_password(self, password: str) -> str:
        """
        비밀번호 해시화
        
        Args:
            password (str): 원본 비밀번호
            
        Returns:
            str: 해시된 비밀번호
        """
        # UTF-8로 인코딩 후 해시
        password_bytes = password.encode('utf-8')
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password_bytes, salt)
        return hashed.decode('utf-8')
    
    def verify_password(self, password: str, hashed_password: str) -> bool:
        """
        비밀번호 검증
        
        Args:
            password (str): 입력된 비밀번호
            hashed_password (str): 저장된 해시 비밀번호
            
        Returns:
            bool: 비밀번호 일치 여부
        """
        password_bytes = password.encode('utf-8')
        hashed_bytes = hashed_password.encode('utf-8')
        return bcrypt.checkpw(password_bytes, hashed_bytes)
    
    def create_user(self, username: str, email: str, password: str, 
                   profile_data: Optional[Dict] = None) -> Tuple[bool, str]:
        """
        새 사용자 생성
        
        Args:
            username (str): 사용자명
            email (str): 이메일
            password (str): 비밀번호
            profile_data (Optional[Dict]): 프로필 정보
            
        Returns:
            Tuple[bool, str]: (성공 여부, 메시지 또는 user_id)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 중복 체크
            cursor.execute('SELECT username, email FROM users WHERE username = ? OR email = ?', 
                          (username, email))
            existing = cursor.fetchone()
            
            if existing:
                if existing[0] == username:
                    return False, "이미 존재하는 사용자명입니다."
                else:
                    return False, "이미 등록된 이메일입니다."
            
            # 고유 user_id 생성
            user_id = str(uuid.uuid4())
            
            # 비밀번호 해시화
            password_hash = self.hash_password(password)
            
            # 사용자 생성
            cursor.execute('''
                INSERT INTO users (user_id, username, email, password_hash)
                VALUES (?, ?, ?, ?)
            ''', (user_id, username, email, password_hash))
            
            # 프로필 정보가 있으면 저장
            if profile_data:
                self.update_user_profile(user_id, profile_data, cursor)
            
            conn.commit()
            print(f"사용자 생성 완료: {username} (ID: {user_id})")
            return True, user_id
            
        except sqlite3.Error as e:
            conn.rollback()
            print(f"사용자 생성 중 오류: {e}")
            return False, f"데이터베이스 오류: {e}"
        finally:
            conn.close()
    
    def authenticate_user(self, username: str, password: str) -> Tuple[bool, Optional[str]]:
        """
        사용자 인증 (로그인)
        
        Args:
            username (str): 사용자명 또는 이메일
            password (str): 비밀번호
            
        Returns:
            Tuple[bool, Optional[str]]: (인증 성공 여부, user_id)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 사용자명 또는 이메일로 검색
            cursor.execute('''
                SELECT user_id, password_hash, is_active 
                FROM users 
                WHERE (username = ? OR email = ?) AND is_active = 1
            ''', (username, username))
            
            user_data = cursor.fetchone()
            
            if not user_data:
                return False, None
            
            user_id, stored_hash, is_active = user_data
            
            # 비밀번호 검증
            if self.verify_password(password, stored_hash):
                # 최근 로그인 시간 업데이트
                cursor.execute('''
                    UPDATE users SET last_login = CURRENT_TIMESTAMP 
                    WHERE user_id = ?
                ''', (user_id,))
                conn.commit()
                
                print(f"로그인 성공: {username}")
                return True, user_id
            else:
                print(f"로그인 실패: 잘못된 비밀번호")
                return False, None
                
        except sqlite3.Error as e:
            print(f"인증 중 오류: {e}")
            return False, None
        finally:
            conn.close()
    
    def update_user_profile(self, user_id: str, profile_data: Dict, cursor=None):
        """
        사용자 프로필 정보 업데이트
        
        Args:
            user_id (str): 사용자 ID
            profile_data (Dict): 프로필 데이터
            cursor: 외부 커서 (트랜잭션용)
        """
        should_close_conn = cursor is None
        if cursor is None:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
        
        try:
            # JSON 직렬화
            preferred_genres = json.dumps(profile_data.get('preferred_genres', []))
            preferred_languages = json.dumps(profile_data.get('preferred_languages', []))
            
            cursor.execute('''
                INSERT OR REPLACE INTO user_profiles 
                (user_id, age_group, preferred_genres, preferred_languages, 
                 listening_time_preference, activity_preference, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ''', (
                user_id,
                profile_data.get('age_group'),
                preferred_genres,
                preferred_languages,
                profile_data.get('listening_time_preference'),
                profile_data.get('activity_preference')
            ))
            
            if should_close_conn:
                conn.commit()
                
        except sqlite3.Error as e:
            print(f"프로필 업데이트 중 오류: {e}")
            if should_close_conn:
                conn.rollback()
        finally:
            if should_close_conn:
                conn.close()
    
    def add_liked_track(self, user_id: str, artist: str, title: str, 
                       spotify_id: Optional[str] = None, rating: int = 5) -> bool:
        """
        좋아요 곡 추가
        
        Args:
            user_id (str): 사용자 ID
            artist (str): 아티스트명
            title (str): 곡 제목
            spotify_id (Optional[str]): Spotify 트랙 ID
            rating (int): 평점 (1-5)
            
        Returns:
            bool: 추가 성공 여부
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO liked_tracks 
                (user_id, artist, title, spotify_id, rating)
                VALUES (?, ?, ?, ?, ?)
            ''', (user_id, artist, title, spotify_id, rating))
            
            conn.commit()
            print(f"좋아요 곡 추가: {artist} - {title}")
            return True
            
        except sqlite3.Error as e:
            print(f"좋아요 곡 추가 중 오류: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def get_user_liked_tracks(self, user_id: str) -> List[Dict]:
        """
        사용자의 좋아요 곡 리스트 가져오기
        
        Args:
            user_id (str): 사용자 ID
            
        Returns:
            List[Dict]: 좋아요 곡 리스트
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT artist, title, spotify_id, rating, liked_at
                FROM liked_tracks 
                WHERE user_id = ?
                ORDER BY liked_at DESC
            ''', (user_id,))
            
            rows = cursor.fetchall()
            
            liked_tracks = []
            for row in rows:
                liked_tracks.append({
                    'artist': row[0],
                    'title': row[1],
                    'spotify_id': row[2],
                    'rating': row[3],
                    'liked_at': row[4]
                })
            
            return liked_tracks
            
        except sqlite3.Error as e:
            print(f"좋아요 곡 조회 중 오류: {e}")
            return []
        finally:
            conn.close()
    
    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """
        사용자 프로필 정보 가져오기
        
        Args:
            user_id (str): 사용자 ID
            
        Returns:
            Optional[Dict]: 사용자 프로필 정보
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # 기본 사용자 정보
            cursor.execute('''
                SELECT username, email, created_at, last_login
                FROM users WHERE user_id = ?
            ''', (user_id,))
            
            user_info = cursor.fetchone()
            if not user_info:
                return None
            
            # 프로필 정보
            cursor.execute('''
                SELECT age_group, preferred_genres, preferred_languages,
                       listening_time_preference, activity_preference
                FROM user_profiles WHERE user_id = ?
            ''', (user_id,))
            
            profile_info = cursor.fetchone()
            
            # 좋아요 곡 수
            cursor.execute('SELECT COUNT(*) FROM liked_tracks WHERE user_id = ?', (user_id,))
            liked_count = cursor.fetchone()[0]
            
            # 결과 구성
            result = {
                'user_id': user_id,
                'username': user_info[0],
                'email': user_info[1],
                'created_at': user_info[2],
                'last_login': user_info[3],
                'liked_tracks_count': liked_count
            }
            
            if profile_info:
                result.update({
                    'age_group': profile_info[0],
                    'preferred_genres': json.loads(profile_info[1]) if profile_info[1] else [],
                    'preferred_languages': json.loads(profile_info[2]) if profile_info[2] else [],
                    'listening_time_preference': profile_info[3],
                    'activity_preference': profile_info[4]
                })
            
            return result
            
        except sqlite3.Error as e:
            print(f"프로필 조회 중 오류: {e}")
            return None
        finally:
            conn.close()
    
    def save_recommendation_history(self, user_id: str, seed_artist: str, seed_title: str,
                                  recommended_tracks: List[Dict], user_weights: Dict,
                                  feedback_score: Optional[float] = None) -> bool:
        """
        추천 이력 저장
        
        Args:
            user_id (str): 사용자 ID
            seed_artist (str): 시드 곡 아티스트
            seed_title (str): 시드 곡 제목
            recommended_tracks (List[Dict]): 추천된 곡 리스트
            user_weights (Dict): 사용자가 설정한 가중치
            feedback_score (Optional[float]): 피드백 점수
            
        Returns:
            bool: 저장 성공 여부
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT INTO recommendation_history 
                (user_id, seed_artist, seed_title, recommended_tracks, user_weights, feedback_score)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                user_id, seed_artist, seed_title,
                json.dumps(recommended_tracks),
                json.dumps(user_weights),
                feedback_score
            ))
            
            conn.commit()
            return True
            
        except sqlite3.Error as e:
            print(f"추천 이력 저장 중 오류: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()
    
    def get_user_recommendation_history(self, user_id: str, limit: int = 10) -> List[Dict]:
        """
        사용자의 추천 이력 가져오기
        
        Args:
            user_id (str): 사용자 ID
            limit (int): 가져올 이력 수
            
        Returns:
            List[Dict]: 추천 이력 리스트
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                SELECT seed_artist, seed_title, recommended_tracks, 
                       user_weights, feedback_score, created_at
                FROM recommendation_history 
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
            ''', (user_id, limit))
            
            rows = cursor.fetchall()
            
            history = []
            for row in rows:
                history.append({
                    'seed_artist': row[0],
                    'seed_title': row[1],
                    'recommended_tracks': json.loads(row[2]),
                    'user_weights': json.loads(row[3]),
                    'feedback_score': row[4],
                    'created_at': row[5]
                })
            
            return history
            
        except sqlite3.Error as e:
            print(f"추천 이력 조회 중 오류: {e}")
            return []
        finally:
            conn.close()
    
    def remove_liked_track(self, user_id: str, artist: str, title: str) -> bool:
        """
        좋아요 곡 제거
        
        Args:
            user_id (str): 사용자 ID
            artist (str): 아티스트명
            title (str): 곡 제목
            
        Returns:
            bool: 제거 성공 여부
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                DELETE FROM liked_tracks 
                WHERE user_id = ? AND artist = ? AND title = ?
            ''', (user_id, artist, title))
            
            if cursor.rowcount > 0:
                conn.commit()
                print(f"좋아요 곡 제거: {artist} - {title}")
                return True
            else:
                print(f"제거할 곡을 찾을 수 없습니다: {artist} - {title}")
                return False
                
        except sqlite3.Error as e:
            print(f"좋아요 곡 제거 중 오류: {e}")
            conn.rollback()
            return False
        finally:
            conn.close()

# 사용 예시 및 테스트 코드
if __name__ == "__main__":
    # UserDatabase 인스턴스 생성
    user_db = UserDatabase()
    
    print("=== 사용자 데이터베이스 테스트 ===")
    
    # 1. 테스트 사용자 생성
    test_profile = {
        'age_group': '20-29',
        'preferred_genres': ['K-Pop', 'Pop', 'R&B'],
        'preferred_languages': ['Korean', 'English'],
        'listening_time_preference': 'evening',
        'activity_preference': 'relax'
    }
    
    success, result = user_db.create_user(
        username="testuser",
        email="test@example.com",
        password="testpassword123",
        profile_data=test_profile
    )
    
    if success:
        test_user_id = result
        print(f"테스트 사용자 생성 성공: {test_user_id}")
        
        # 2. 로그인 테스트
        auth_success, user_id = user_db.authenticate_user("testuser", "testpassword123")
        if auth_success:
            print(f"로그인 성공: {user_id}")
            
            # 3. 좋아요 곡 추가
            test_tracks = [
                ("BTS", "Dynamite", "4qiWQ5d5NL1nPR9cgxVKs9"),
                ("IU", "Through the Night", None),
                ("NewJeans", "Attention", None)
            ]
            
            for artist, title, spotify_id in test_tracks:
                user_db.add_liked_track(user_id, artist, title, spotify_id)
            
            # 4. 좋아요 곡 조회
            liked_tracks = user_db.get_user_liked_tracks(user_id)
            print(f"\n좋아요 곡 수: {len(liked_tracks)}")
            for track in liked_tracks:
                print(f"  - {track['artist']} - {track['title']} (평점: {track['rating']})")
            
            # 5. 프로필 조회
            profile = user_db.get_user_profile(user_id)
            if profile:
                print(f"\n사용자 프로필:")
                print(f"  사용자명: {profile['username']}")
                print(f"  이메일: {profile['email']}")
                print(f"  좋아요 곡 수: {profile['liked_tracks_count']}")
                print(f"  선호 장르: {profile.get('preferred_genres', [])}")
            
            # 6. 추천 이력 저장 테스트
            test_recommendations = [
                {"artist": "Taylor Swift", "title": "Anti-Hero", "score": 0.95},
                {"artist": "Adele", "title": "Easy On Me", "score": 0.87}
            ]
            
            test_weights = {"user": 0.4, "lyrics": 0.3, "audio": 0.3}
            
            user_db.save_recommendation_history(
                user_id, "BTS", "Dynamite", 
                test_recommendations, test_weights, 4.5
            )
            
            print("\n추천 이력 저장 완료")
            
        else:
            print("로그인 실패")
    else:
        print(f"사용자 생성 실패: {result}")
    
    print("\n=== 테스트 완료 ===")