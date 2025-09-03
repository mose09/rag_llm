import os
import json
from enum import Enum
from typing import List, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TESTING = "testing"

class Settings:
    """애플리케이션 설정 관리 클래스"""
    
    def __init__(self):
        # 환경 변수에서 값 읽기
        self.environment = os.getenv("ENVIRONMENT", "development")
        self.debug = self.environment == "development"
        
        # 서버 설정
        self.backend_host = os.getenv("BACKEND_HOST", "0.0.0.0")
        self.backend_port = int(os.getenv("BACKEND_PORT", "8000"))
        self.frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")
        
        # CORS 설정
        cors_origins_str = os.getenv("CORS_ORIGINS", '["http://localhost:3000"]')
        try:
            self.cors_origins = json.loads(cors_origins_str)
        except json.JSONDecodeError:
            self.cors_origins = ["http://localhost:3000"]
        
        # LLM 설정
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://10.250.141.23:11434")
        self.llm_model = os.getenv("LLM_MODEL", "orieg/gemma3-tools:27b")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M")
        
        # 외부 LLM API 설정
        self.external_llm_api_key = self._validate_required_env("EXTERNAL_LLM_API_KEY", "Google Gemini API 키가 설정되지 않았습니다.")
        self.external_llm_api_url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        self.external_llm_model = "gemini-2.0-flash"
        
        # Azure OpenAI 설정
        self.aoai_endpoint = os.getenv("AOAI_ENDPOINT", "")
        self.aoai_api_key = os.getenv("AOAI_API_KEY", "")
        self.aoai_api_version = os.getenv("AOAI_API_VERSION", "2024-10-21")
        
        # Azure OpenAI 설정 로깅
        if self.debug:
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"Azure OpenAI 설정 로드: endpoint={'설정됨' if self.aoai_endpoint else '없음'}, api_key={'설정됨' if self.aoai_api_key else '없음'}, api_version={self.aoai_api_version}")
        self.aoai_deploy_gpt4o_mini = os.getenv("AOAI_DEPLOY_GPT4O_MINI", "gpt-4o-mini")
        self.aoai_deploy_gpt4o = os.getenv("AOAI_DEPLOY_GPT4O", "gpt-4o")
        self.aoai_deploy_embed_3_large = os.getenv("AOAI_DEPLOY_EMBED_3_LARGE", "text-embedding-3-large")
        self.aoai_deploy_embed_3_small = os.getenv("AOAI_DEPLOY_EMBED_3_SMALL", "text-embedding-3-small")
        self.aoai_deploy_embed_ada = os.getenv("AOAI_DEPLOY_EMBED_ADA", "text-embedding-ada-002")
        
        # 성능 설정
        self.max_retries = int(os.getenv("MAX_RETRIES", "3"))
        self.health_check_timeout = int(os.getenv("HEALTH_CHECK_TIMEOUT", "10"))
        self.llm_request_timeout = int(os.getenv("LLM_REQUEST_TIMEOUT", "180"))
        self.max_context_length = int(os.getenv("MAX_CONTEXT_LENGTH", "8000"))
        self.max_file_size_mb = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
        
        # 임베딩 설정
        self.default_chunk_size = int(os.getenv("DEFAULT_CHUNK_SIZE", "1000"))
        self.default_chunk_overlap = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "200"))
        
        # 저장소 설정
        self.vector_index_dir = Path(os.getenv("VECTOR_INDEX_DIR", "./vector_index"))
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", "./uploads"))
        
        # 디렉토리 생성
        self.vector_index_dir.mkdir(exist_ok=True)
        self.upload_dir.mkdir(exist_ok=True)
        
        # 로깅 설정
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.log_file_path = Path(os.getenv("LOG_FILE_PATH", "./logs/app.log"))
        
        # 로그 디렉토리 생성
        self.log_file_path.parent.mkdir(exist_ok=True)
        
        # 보안 설정
        self.api_key_required = os.getenv("API_KEY_REQUIRED", "false").lower() == "true"
        self.api_key = os.getenv("API_KEY", "your-secret-api-key-here")
        
        # 재시도 딜레이 (초)
        self.retry_delay = 1.0
    
    def _validate_required_env(self, env_key: str, error_message: str) -> str:
        """필수 환경변수 검증"""
        value = os.getenv(env_key)
        if not value:
            if self.is_production():
                raise ValueError(f"[환경변수 오류] {error_message}")
            else:
                import logging
                logger = logging.getLogger(__name__)
                logger.warning(f"개발환경에서 {env_key}가 설정되지 않았습니다. 일부 기능이 제한될 수 있습니다.")
                return ""
        return value
    
    def validate_configuration(self) -> Dict[str, Any]:
        """설정 검증 및 상태 반환"""
        validation_result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "services_available": {}
        }
        
        # Ollama 서비스 검증
        if not self.ollama_base_url:
            validation_result["errors"].append("Ollama 서버 URL이 설정되지 않았습니다.")
            validation_result["valid"] = False
        
        # Azure OpenAI 검증
        azure_available = bool(self.aoai_endpoint and self.aoai_api_key)
        validation_result["services_available"]["azure_openai"] = azure_available
        if not azure_available and self.is_production():
            validation_result["warnings"].append("Azure OpenAI 설정이 없어 일부 모델을 사용할 수 없습니다.")
        
        # 외부 LLM 검증
        external_llm_available = bool(self.external_llm_api_key)
        validation_result["services_available"]["external_llm"] = external_llm_available
        
        # 디렉터리 권한 확인
        try:
            self.upload_dir.mkdir(exist_ok=True)
            self.vector_index_dir.mkdir(exist_ok=True)
            test_file = self.upload_dir / ".test"
            test_file.touch()
            test_file.unlink()
        except Exception as e:
            validation_result["errors"].append(f"디렉터리 권한 오류: {str(e)}")
            validation_result["valid"] = False
        
        return validation_result
    
    def is_development(self) -> bool:
        """개발 환경인지 확인"""
        return self.environment == Environment.DEVELOPMENT
    
    def is_production(self) -> bool:
        """운영 환경인지 확인"""
        return self.environment == Environment.PRODUCTION
    
    def is_testing(self) -> bool:
        """테스트 환경인지 확인"""
        return self.environment == Environment.TESTING
    
    def get_database_url(self) -> str:
        """데이터베이스 URL 생성 (향후 확장용)"""
        return f"sqlite:///{self.vector_index_dir}/database.db"
    
    def print_config(self):
        """현재 설정 출력 (디버깅용)"""
        print("=== 현재 설정 ===")
        print(f"환경: {self.environment}")
        print(f"디버그 모드: {self.debug}")
        print(f"서버: {self.backend_host}:{self.backend_port}")
        print(f"Ollama: {self.ollama_base_url}")
        print(f"LLM 모델: {self.llm_model}")
        print(f"최대 재시도: {self.max_retries}")
        print(f"업로드 디렉토리: {self.upload_dir}")
        print(f"벡터 인덱스 디렉토리: {self.vector_index_dir}")
        print("================")

# 전역 설정 인스턴스
settings = Settings()
