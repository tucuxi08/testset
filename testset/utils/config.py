"""
환경설정 및 API 키 관리 모듈
"""

import os
from typing import Dict, Any
from pathlib import Path

# 프로젝트 루트 디렉토리
PROJECT_ROOT = Path(__file__).parent.parent

# ================================
# API 키 설정
# ================================

# Spotify API 설정
SPOTIFY_CLIENT_ID = os.getenv('SPOTIFY_CLIENT_ID', '7529f83f181248e1a0a021a671463d83')
SPOTIFY_CLIENT_SECRET = os.getenv('SPOTIFY_CLIENT_SECRET', 'f2b9075bff17433398cbd111d007afdb')

# Musixmatch API 설정
MUSIXMATCH_API_KEY = os.getenv('MUSIXMATCH_API_KEY', 'your_musixmatch_api_key')

# ================================
# 데이터베이스 설정
# ================================

# SQLite 데이터베이스 경로
DATABASE_CONFIG = {
    'users_db': PROJECT_ROOT / 'data' / 'users.db',
    'lyrics_cache_db': PROJECT_ROOT / 'data' / 'lyrics_cache.db',
    'audio_features_cache_db': PROJECT_ROOT / 'data' / 'audio_features_cache.db'
}

# ================================
# 모델 설정
# ================================

# 딥러닝 모델 설정
MODEL_CONFIG = {
    'user_embedding_dim': 64,
    'lyrics_embedding_dim': 384,  # Sentence-BERT 기본 차원
    'audio_feature_dim': 13,      # Spotify audio features 수
    'hidden_dims': [256, 128, 64],
    'dropout_rate': 0.3,
    'num_genres': 20
}

# 모델 파일 경로
MODEL_PATHS = {
    'recommender_model': PROJECT_ROOT / 'model' / 'music_recommender.pth',
    'user_embeddings': PROJECT_ROOT / 'model' / 'user_embeddings.pkl',
    'model_checkpoints': PROJECT_ROOT / 'model' / 'checkpoints'
}

# 학습 설정
TRAINING_CONFIG = {
    'batch_size': 64,
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,
    'num_epochs': 50,
    'early_stopping_patience': 10,
    'validation_split': 0.2,
    'negative_sampling_ratio': 3
}

# ================================
# 데이터 경로 설정
# ================================

# 데이터 파일 경로
DATA_PATHS = {
    'lyrics_data': PROJECT_ROOT / 'data' / 'lyrics_data.json',
    'audio_features_data': PROJECT_ROOT / 'data' / 'audio_features_data.json',
    'lyrics_embeddings': PROJECT_ROOT / 'data' / 'lyrics_embeddings.json',
    'processed_dataset': PROJECT_ROOT / 'data' / 'processed_dataset.npz',
    'user_interactions': PROJECT_ROOT / 'data' / 'user_interactions.json'
}

# ================================
# XAI 설정
# ================================

# SHAP 설명기 설정
XAI_CONFIG = {
    'max_evals': 100,           # SHAP 최대 평가 횟수
    'background_samples': 50,   # 배경 샘플 수
    'explanation_cache_size': 1000,  # 설명 캐시 크기
    'feature_groups': {
        'user': 'user_encoded',
        'lyrics': 'lyrics_encoded',
        'audio': 'audio_encoded'
    }
}

# ================================
# API 서버 설정
# ================================

# FastAPI 서버 설정
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'debug': True,
    'reload': True,
    'log_level': 'info'
}

# CORS 설정
CORS_CONFIG = {
    'allow_origins': ['*'],  # 실제 운영에서는 특정 도메인만 허용
    'allow_credentials': True,
    'allow_methods': ['*'],
    'allow_headers': ['*']
}

# JWT 토큰 설정
JWT_CONFIG = {
    'secret_key': os.getenv('JWT_SECRET_KEY', 'your_jwt_secret_key_here'),
    'algorithm': 'HS256',
    'access_token_expire_minutes': 30
}

# ================================
# 추천 시스템 설정
# ================================

# 추천 파라미터
RECOMMENDATION_CONFIG = {
    'default_num_recommendations': 10,
    'max_recommendations': 50,
    'candidate_multiplier': 3,    # 후보 곡 배수
    'diversity_factor': 0.3,      # 다양성 가중치
    'min_score_threshold': 0.1,   # 최소 추천 점수
    'enable_caching': True,       # 추천 결과 캐싱
    'cache_ttl_minutes': 60       # 캐시 유효시간
}

# 재추천 설정
RERANK_CONFIG = {
    'weight_ranges': {
        'user': (0.1, 2.0),
        'lyrics': (0.1, 2.0),
        'audio': (0.1, 2.0)
    },
    'learning_rate': 0.1,
    'feedback_history_limit': 100
}

# ================================
# 데이터 수집 설정
# ================================

# API 호출 제한 설정
API_LIMITS = {
    'spotify': {
        'requests_per_second': 10,
        'requests_per_minute': 100,
        'retry_attempts': 3
    },
    'musixmatch': {
        'requests_per_second': 1,
        'requests_per_minute': 30,
        'daily_limit': 2000,
        'retry_attempts': 3
    }
}

# 캐싱 설정
CACHE_CONFIG = {
    'enable_disk_cache': True,
    'cache_dir': PROJECT_ROOT / 'cache',
    'max_cache_size_mb': 500,
    'cache_expiry_days': 30
}

# ================================
# 로깅 설정
# ================================

# 로그 설정
LOGGING_CONFIG = {
    'version': 1,
    'disable_existing_loggers': False,
    'formatters': {
        'standard': {
            'format': '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        },
        'detailed': {
            'format': '%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s'
        }
    },
    'handlers': {
        'default': {
            'level': 'INFO',
            'formatter': 'standard',
            'class': 'logging.StreamHandler',
        },
        'file': {
            'level': 'DEBUG',
            'formatter': 'detailed',
            'class': 'logging.FileHandler',
            'filename': PROJECT_ROOT / 'logs' / 'music_recommender.log',
            'mode': 'a',
        }
    },
    'loggers': {
        '': {
            'handlers': ['default', 'file'],
            'level': 'DEBUG',
            'propagate': False
        }
    }
}

# ================================
# 환경별 설정
# ================================

# 환경 감지
ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')

# 개발 환경 설정
if ENVIRONMENT == 'development':
    MODEL_CONFIG['dropout_rate'] = 0.5  # 높은 드롭아웃
    TRAINING_CONFIG['num_epochs'] = 10   # 빠른 학습
    API_CONFIG['debug'] = True
    API_CONFIG['reload'] = True

# 운영 환경 설정
elif ENVIRONMENT == 'production':
    MODEL_CONFIG['dropout_rate'] = 0.3
    TRAINING_CONFIG['num_epochs'] = 100
    API_CONFIG['debug'] = False
    API_CONFIG['reload'] = False
    CORS_CONFIG['allow_origins'] = ['https://yourdomain.com']  # 특정 도메인만 허용

# 테스트 환경 설정
elif ENVIRONMENT == 'testing':
    DATABASE_CONFIG['users_db'] = PROJECT_ROOT / 'data' / 'test_users.db'
    RECOMMENDATION_CONFIG['enable_caching'] = False
    XAI_CONFIG['max_evals'] = 10  # 빠른 테스트

# ================================
# 유틸리티 함수들
# ================================

def get_config(config_name: str) -> Dict[str, Any]:
    """
    설정 딕셔너리 반환
    
    Args:
        config_name (str): 설정 이름
        
    Returns:
        Dict[str, Any]: 설정 딕셔너리
    """
    config_map = {
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'api': API_CONFIG,
        'recommendation': RECOMMENDATION_CONFIG,
        'xai': XAI_CONFIG,
        'database': DATABASE_CONFIG,
        'data_paths': DATA_PATHS,
        'model_paths': MODEL_PATHS,
        'rerank': RERANK_CONFIG,
        'cache': CACHE_CONFIG,
        'api_limits': API_LIMITS,
        'cors': CORS_CONFIG,
        'jwt': JWT_CONFIG,
        'logging': LOGGING_CONFIG
    }
    
    return config_map.get(config_name, {})

def validate_api_keys() -> Dict[str, bool]:
    """
    API 키 유효성 검사
    
    Returns:
        Dict[str, bool]: API별 유효성 여부
    """
    validation_results = {}
    
    # Spotify API 키 검사
    spotify_valid = (
        SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_ID != 'your_spotify_client_id' and
        SPOTIFY_CLIENT_SECRET and SPOTIFY_CLIENT_SECRET != 'your_spotify_client_secret'
    )
    validation_results['spotify'] = spotify_valid
    
    # Musixmatch API 키 검사
    musixmatch_valid = (
        MUSIXMATCH_API_KEY and MUSIXMATCH_API_KEY != 'your_musixmatch_api_key'
    )
    validation_results['musixmatch'] = musixmatch_valid
    
    # JWT 시크릿 키 검사
    jwt_valid = (
        JWT_CONFIG['secret_key'] and 
        JWT_CONFIG['secret_key'] != 'your_jwt_secret_key_here'
    )
    validation_results['jwt'] = jwt_valid
    
    return validation_results

def setup_directories():
    """필요한 디렉토리들 생성"""
    directories = [
        PROJECT_ROOT / 'data',
        PROJECT_ROOT / 'model',
        PROJECT_ROOT / 'model' / 'checkpoints',
        PROJECT_ROOT / 'cache',
        PROJECT_ROOT / 'logs',
        PROJECT_ROOT / 'exports'
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

def get_device_config() -> Dict[str, Any]:
    """디바이스 설정 반환 (GPU/CPU)"""
    import torch
    
    device_config = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0
    }
    
    if torch.cuda.is_available():
        device_config.update({
            'device_name': torch.cuda.get_device_name(0),
            'memory_total': torch.cuda.get_device_properties(0).total_memory,
            'memory_allocated': torch.cuda.memory_allocated(0),
            'memory_cached': torch.cuda.memory_reserved(0)
        })
    
    return device_config

def load_environment_variables():
    """환경 변수 로드 (.env 파일 지원)"""
    try:
        from dotenv import load_dotenv
        env_path = PROJECT_ROOT / '.env'
        if env_path.exists():
            load_dotenv(env_path)
            print(f"환경 변수 로드 완료: {env_path}")
        else:
            print("⚠️ .env 파일을 찾을 수 없습니다. 기본 설정을 사용합니다.")
    except ImportError:
        print("⚠️ python-dotenv가 설치되지 않았습니다. 시스템 환경 변수를 사용합니다.")

def create_sample_env_file():
    """샘플 .env 파일 생성"""
    sample_env_content = """# Spotify API 설정
SPOTIFY_CLIENT_ID=your_spotify_client_id_here
SPOTIFY_CLIENT_SECRET=your_spotify_client_secret_here

# Musixmatch API 설정
MUSIXMATCH_API_KEY=your_musixmatch_api_key_here

# JWT 설정
JWT_SECRET_KEY=your_super_secret_jwt_key_here

# 환경 설정
ENVIRONMENT=development

# 데이터베이스 URL (선택사항)
DATABASE_URL=sqlite:///./music_recommender.db

# 로깅 레벨
LOG_LEVEL=INFO

# 추천 시스템 설정
MAX_RECOMMENDATIONS=50
ENABLE_CACHING=true
CACHE_TTL_MINUTES=60
"""
    
    env_path = PROJECT_ROOT / '.env.sample'
    with open(env_path, 'w', encoding='utf-8') as f:
        f.write(sample_env_content)
    
    print(f"샘플 환경 파일 생성 완료: {env_path}")
    print("이 파일을 .env로 복사하고 실제 API 키를 입력하세요.")

# ================================
# 설정 검증 및 초기화
# ================================

def validate_configuration() -> Dict[str, Any]:
    """전체 설정 검증"""
    validation_report = {
        'api_keys': validate_api_keys(),
        'directories_exist': True,
        'device_info': get_device_config(),
        'environment': ENVIRONMENT,
        'warnings': [],
        'errors': []
    }
    
    # 디렉토리 존재 확인
    try:
        setup_directories()
    except Exception as e:
        validation_report['directories_exist'] = False
        validation_report['errors'].append(f"디렉토리 생성 실패: {e}")
    
    # API 키 경고
    api_results = validation_report['api_keys']
    if not api_results['spotify']:
        validation_report['warnings'].append("Spotify API 키가 설정되지 않았습니다.")
    if not api_results['musixmatch']:
        validation_report['warnings'].append("Musixmatch API 키가 설정되지 않았습니다.")
    if not api_results['jwt']:
        validation_report['warnings'].append("JWT 시크릿 키가 기본값입니다. 보안을 위해 변경하세요.")
    
    # 모델 파일 존재 확인
    model_file = MODEL_PATHS['recommender_model']
    if not model_file.exists():
        validation_report['warnings'].append(f"학습된 모델 파일이 없습니다: {model_file}")
    
    return validation_report

def print_configuration_summary():
    """설정 요약 출력"""
    print("=" * 60)
    print("🎵 Music Recommendation System Configuration")
    print("=" * 60)
    
    # 환경 정보
    print(f"Environment: {ENVIRONMENT}")
    print(f"Project Root: {PROJECT_ROOT}")
    
    # 디바이스 정보
    device_info = get_device_config()
    print(f"Device: {device_info['device']}")
    if device_info['cuda_available']:
        print(f"GPU: {device_info['device_name']}")
    
    # API 키 상태
    api_status = validate_api_keys()
    print(f"Spotify API: {'✓' if api_status['spotify'] else '✗'}")
    print(f"Musixmatch API: {'✓' if api_status['musixmatch'] else '✗'}")
    
    # 모델 설정
    print(f"Model Architecture: {MODEL_CONFIG['hidden_dims']}")
    print(f"Embedding Dims: User({MODEL_CONFIG['user_embedding_dim']}), "
          f"Lyrics({MODEL_CONFIG['lyrics_embedding_dim']}), "
          f"Audio({MODEL_CONFIG['audio_feature_dim']})")
    
    print("=" * 60)

# ================================
# 설정 업데이트 함수들
# ================================

def update_model_config(**kwargs):
    """모델 설정 업데이트"""
    global MODEL_CONFIG
    MODEL_CONFIG.update(kwargs)

def update_training_config(**kwargs):
    """학습 설정 업데이트"""
    global TRAINING_CONFIG
    TRAINING_CONFIG.update(kwargs)

def update_api_config(**kwargs):
    """API 설정 업데이트"""
    global API_CONFIG
    API_CONFIG.update(kwargs)

# ================================
# 초기화 실행
# ================================

# 모듈 import 시 자동 실행
if __name__ != "__main__":
    # 환경 변수 로드
    load_environment_variables()
    
    # 필요한 디렉토리 생성
    try:
        setup_directories()
    except Exception as e:
        print(f"⚠️ 디렉토리 설정 중 오류: {e}")

# ================================
# 테스트 및 디버그용 코드
# ================================

if __name__ == "__main__":
    print("🔧 Configuration Module Test")
    print("=" * 50)
    
    # 환경 변수 로드
    load_environment_variables()
    
    # 설정 검증
    validation_report = validate_configuration()
    
    # 결과 출력
    print("\n📋 Validation Report:")
    print(f"Environment: {validation_report['environment']}")
    print(f"Directories: {'✓' if validation_report['directories_exist'] else '✗'}")
    
    print("\n🔑 API Keys:")
    for api, status in validation_report['api_keys'].items():
        print(f"  {api}: {'✓' if status else '✗'}")
    
    print(f"\n💻 Device: {validation_report['device_info']['device']}")
    
    if validation_report['warnings']:
        print("\n⚠️ Warnings:")
        for warning in validation_report['warnings']:
            print(f"  - {warning}")
    
    if validation_report['errors']:
        print("\n❌ Errors:")
        for error in validation_report['errors']:
            print(f"  - {error}")
    
    # 설정 요약 출력
    print("\n")
    print_configuration_summary()
    
    # 샘플 환경 파일 생성 옵션
    response = input("\n샘플 .env 파일을 생성하시겠습니까? (y/n): ")
    if response.lower() == 'y':
        create_sample_env_file()
    
    print("\n✅ Configuration test completed!")