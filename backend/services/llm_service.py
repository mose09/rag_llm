import requests
import asyncio
from typing import Optional
import logging

logger = logging.getLogger(__name__)

class LLMService:
    """LLM 서비스 관리 클래스"""
    
    def __init__(self, ollama_base_url: str, llm_model: str, 
                 external_llm_service=None, azure_openai_service=None,
                 max_retries: int = 3, retry_delay: float = 1.0, 
                 health_check_timeout: int = 10):
        self.ollama_base_url = ollama_base_url
        self.llm_model = llm_model
        self.external_llm_service = external_llm_service
        self.azure_openai_service = azure_openai_service
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.health_check_timeout = health_check_timeout
    
    async def generate_response(self, question: str, context: str, model_id: str = "local_ollama") -> str:
        """LLM 응답 생성"""
        prompt = self._build_prompt(question, context)
        
        # Azure OpenAI 모델 선택
        if model_id.startswith("azure_"):
            return await self._query_azure_openai(prompt, model_id)
        
        # 외부 LLM 모델 선택
        elif model_id == "external_gemini":
            return await self._query_external_llm(prompt)
        
        # 로컬 Ollama 모델 사용
        else:
            return await self._query_local_ollama(prompt)
    
    async def check_health(self) -> bool:
        """서비스 상태 확인"""
        try:
            response = requests.get(
                f"{self.ollama_base_url}/api/tags",
                timeout=self.health_check_timeout
            )
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Ollama 헬스체크 실패: {str(e)}")
            return False
    
    def _build_prompt(self, question: str, context: str) -> str:
        """프롬프트 구성"""
        return f"""다음 문서들을 참고하여 질문에 답변해주세요.

문서 내용:
{context}

질문: {question}

답변 지침:
1. 제공된 문서를 바탕으로 정확하고 구체적인 답변을 제공하세요.
2. 문서에서 직접 인용할 수 있는 내용이 있다면 인용하세요.
3. 문서에 없는 내용은 추측하지 마세요.
4. 한국어로 답변하세요.
5. 답변에 사용한 청크 번호를 명시하세요.
6. **답변을 마크다운(Markdown) 형식으로 작성하세요.**

마크다운 형식 지침:
- 제목은 # (H1), ## (H2), ### (H3) 사용
- 강조할 내용은 **굵게** 표시
- 목록은 - 또는 1. 사용
- 인용구는 > 사용
- 코드나 기술용어는 `코드` 형식 사용
- 표가 필요한 경우 | 테이블 | 형식 | 사용 |
- 줄바꿈은 2개 공백 + 엔터 또는 빈 줄로 구분

답변:"""
    
    async def _query_azure_openai(self, prompt: str, model_id: str) -> str:
        """Azure OpenAI 쿼리"""
        if not self.azure_openai_service or not self.azure_openai_service.is_available():
            logger.warning("Azure OpenAI 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
            return await self._query_local_ollama(prompt)
        
        try:
            # 모델 ID에 따라 실제 모델명 결정
            if model_id == "azure_gpt4o":
                model_name = "gpt-4o"
            elif model_id == "azure_gpt4o_mini":
                model_name = "gpt-4o-mini"
            else:
                model_name = "gpt-4o"
            
            logger.info(f"Azure OpenAI LLM 사용: {model_id}")
            response = self.azure_openai_service.create_completion(prompt, model_name)
            return response
            
        except Exception as e:
            logger.error(f"Azure OpenAI LLM 오류: {str(e)}")
            logger.warning("Azure OpenAI를 사용할 수 없어 로컬 Ollama로 폴백")
            return await self._query_local_ollama(prompt)
    
    async def _query_external_llm(self, prompt: str) -> str:
        """외부 LLM 쿼리"""
        if not self.external_llm_service or not self.external_llm_service.is_available():
            logger.warning("외부 LLM 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
            return await self._query_local_ollama(prompt)
        
        try:
            logger.info("외부 Gemini LLM 사용")
            return await self.external_llm_service.generate_response(prompt)
        except Exception as e:
            logger.error(f"외부 LLM 오류: {str(e)}")
            logger.warning("외부 LLM 서비스를 사용할 수 없어 로컬 Ollama로 폴백")
            return await self._query_local_ollama(prompt)
    
    async def _query_local_ollama(self, prompt: str) -> str:
        """로컬 Ollama 쿼리"""
        # 서버 헬스체크
        if not await self.check_health():
            logger.error("Ollama 서버가 응답하지 않습니다.")
            return "죄송합니다. 현재 AI 서버가 응답하지 않습니다. 잠시 후 다시 시도해주세요."
        
        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    f"{self.ollama_base_url}/api/generate",
                    json={
                        "model": self.llm_model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.7,
                            "top_p": 0.9,
                            "max_tokens": 1000
                        }
                    },
                    timeout=180
                )
                
                if response.status_code == 200:
                    result = response.json()
                    answer = result.get("response", "").strip()
                    
                    if answer:
                        logger.info(f"로컬 LLM 응답 성공 (시도 {attempt + 1})")
                        return answer
                    else:
                        logger.warning(f"로컬 LLM 응답이 비어있음 (시도 {attempt + 1})")
                else:
                    logger.error(f"로컬 LLM API 오류 (시도 {attempt + 1}): {response.status_code}")
                
            except requests.exceptions.Timeout:
                logger.error(f"로컬 LLM API 타임아웃 (시도 {attempt + 1})")
            except Exception as e:
                logger.error(f"로컬 LLM 질의 오류 (시도 {attempt + 1}): {str(e)}")
            
            # 재시도 전 대기
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        return "죄송합니다. 현재 AI 모델에 연결할 수 없습니다. 나중에 다시 시도해주세요."