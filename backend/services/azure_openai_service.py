import os
import logging
from typing import List, Dict, Any
from openai import AzureOpenAI
from config.settings import settings

logger = logging.getLogger(__name__)

class AzureOpenAIService:
    """Azure OpenAI 서비스 클래스"""
    
    def __init__(self):
        self.endpoint = settings.aoai_endpoint
        self.api_key = settings.aoai_api_key
        self.api_version = settings.aoai_api_version
        
        logger.info(f"Azure OpenAI 설정 확인: endpoint={self.endpoint}, api_key={'설정됨' if self.api_key else '없음'}, api_version={self.api_version}")
        
        # Azure OpenAI 클라이언트 초기화
        if self.endpoint and self.api_key:
            try:
                self.client = AzureOpenAI(
                    azure_endpoint=self.endpoint,
                    api_key=self.api_key,
                    api_version=self.api_version
                )
                logger.info("Azure OpenAI 클라이언트 초기화 완료")
            except Exception as e:
                logger.error(f"Azure OpenAI 클라이언트 초기화 실패: {str(e)}")
                self.client = None
        else:
            self.client = None
            logger.warning("Azure OpenAI 설정이 없습니다. endpoint 또는 api_key가 누락되었습니다.")
    
    def is_available(self) -> bool:
        """Azure OpenAI 서비스 사용 가능 여부 확인"""
        return self.client is not None
    
    def create_embedding(self, text: str, model: str = None) -> List[float]:
        """Azure OpenAI 임베딩 생성"""
        if not self.is_available():
            raise Exception("Azure OpenAI 서비스가 사용할 수 없습니다.")
        
        try:
            # 기본 모델 설정
            if not model:
                model = settings.aoai_deploy_embed_3_large
            
            response = self.client.embeddings.create(
                input=text,
                model=model
            )
            
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Azure OpenAI 임베딩 생성 오류: {str(e)}")
            raise e
    
    def create_embeddings_batch(self, texts: List[str], model: str = None) -> List[List[float]]:
        """Azure OpenAI 배치 임베딩 생성"""
        if not self.is_available():
            raise Exception("Azure OpenAI 서비스가 사용할 수 없습니다.")
        
        try:
            # 기본 모델 설정
            if not model:
                model = settings.aoai_deploy_embed_3_large
            
            response = self.client.embeddings.create(
                input=texts,
                model=model
            )
            
            return [data.embedding for data in response.data]
            
        except Exception as e:
            logger.error(f"Azure OpenAI 배치 임베딩 생성 오류: {str(e)}")
            raise e
    
    def get_available_models(self) -> Dict[str, str]:
        """사용 가능한 Azure OpenAI 모델 목록 반환"""
        return {
            "embed_3_large": settings.aoai_deploy_embed_3_large,
            "embed_3_small": settings.aoai_deploy_embed_3_small,
            "embed_ada": settings.aoai_deploy_embed_ada,
            "gpt4o_mini": settings.aoai_deploy_gpt4o_mini,
            "gpt4o": settings.aoai_deploy_gpt4o
        }
    
    def test_connection(self) -> bool:
        """Azure OpenAI 연결 테스트"""
        try:
            if not self.is_available():
                return False
            
            # 간단한 임베딩 생성으로 연결 테스트
            test_embedding = self.create_embedding("test", settings.aoai_deploy_embed_3_small)
            return len(test_embedding) > 0
            
        except Exception as e:
            logger.error(f"Azure OpenAI 연결 테스트 실패: {str(e)}")
            return False
    
    def create_chat_completion(self, messages: List[Dict[str, str]], model: str = None, temperature: float = 0.7) -> str:
        """Azure OpenAI 채팅 완성 생성"""
        if not self.is_available():
            raise Exception("Azure OpenAI 서비스가 사용할 수 없습니다.")
        
        try:
            # 기본 모델 설정
            if not model:
                model = settings.aoai_deploy_gpt4o
            
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=4000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Azure OpenAI 채팅 완성 생성 오류: {str(e)}")
            raise e
    
    def create_completion(self, prompt: str, model: str = None, temperature: float = 0.7) -> str:
        """Azure OpenAI 텍스트 완성 생성"""
        if not self.is_available():
            raise Exception("Azure OpenAI 서비스가 사용할 수 없습니다.")
        
        try:
            # 기본 모델 설정
            if not model:
                model = settings.aoai_deploy_gpt4o
            
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=4000
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"Azure OpenAI 텍스트 완성 생성 오류: {str(e)}")
            raise e 