import requests
import json
import logging
from typing import Dict, Any, Optional
from config.settings import settings

logger = logging.getLogger(__name__)

class ExternalLLMService:
    """외부 LLM API 서비스 클래스"""
    
    def __init__(self):
        self.api_key = settings.external_llm_api_key
        self.api_url = settings.external_llm_api_url
        self.model = settings.external_llm_model
        self.timeout = settings.llm_request_timeout
        self.max_retries = settings.max_retries
    
    async def generate_response(self, prompt: str) -> str:
        """외부 LLM API를 사용하여 응답 생성"""
        try:
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key
            }
            
            payload = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": prompt
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": 0.7,
                    "topP": 0.9,
                    "maxOutputTokens": 1000
                }
            }
            
            for attempt in range(self.max_retries):
                try:
                    response = requests.post(
                        self.api_url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout
                    )
                    
                    if response.status_code == 200:
                        result = response.json()
                        answer = result.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "").strip()
                        
                        if answer:
                            logger.info(f"외부 LLM 응답 성공 (시도 {attempt + 1})")
                            return answer
                        else:
                            logger.warning(f"외부 LLM 응답이 비어있음 (시도 {attempt + 1})")
                    
                    else:
                        logger.error(f"외부 LLM API 오류 (시도 {attempt + 1}): {response.status_code} - {response.text}")
                
                except requests.exceptions.Timeout:
                    logger.error(f"외부 LLM API 타임아웃 (시도 {attempt + 1})")
                except Exception as e:
                    logger.error(f"외부 LLM 질의 오류 (시도 {attempt + 1}): {str(e)}")
            
            # 모든 시도 실패
            return "죄송합니다. 외부 AI 서비스에 연결할 수 없습니다."
            
        except Exception as e:
            logger.error(f"외부 LLM 서비스 오류: {str(e)}")
            return f"외부 AI 서비스 오류: {str(e)}"
    
    def is_available(self) -> bool:
        """외부 LLM 서비스 사용 가능 여부 확인"""
        return bool(self.api_key and self.api_key != "your-api-key-here") 