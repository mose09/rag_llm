import re
import mimetypes
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ValidationError(Exception):
    """유효성 검사 오류"""
    pass

class FileValidator:
    """파일 유효성 검사"""
    
    ALLOWED_EXTENSIONS = {'.pdf', '.txt', '.docx', '.doc'}
    MAX_FILE_SIZE_MB = 50
    
    @classmethod
    def validate_file(cls, file_path: Path, max_size_mb: Optional[int] = None) -> Dict[str, Any]:
        """파일 유효성 검사"""
        max_size_mb = max_size_mb or cls.MAX_FILE_SIZE_MB
        result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "file_info": {}
        }
        
        try:
            # 파일 존재 확인
            if not file_path.exists():
                result["errors"].append("파일이 존재하지 않습니다.")
                result["valid"] = False
                return result
            
            # 파일 확장자 확인
            if file_path.suffix.lower() not in cls.ALLOWED_EXTENSIONS:
                result["errors"].append(f"지원하지 않는 파일 형식입니다. 지원 형식: {', '.join(cls.ALLOWED_EXTENSIONS)}")
                result["valid"] = False
            
            # 파일 크기 확인
            file_size = file_path.stat().st_size
            file_size_mb = file_size / (1024 * 1024)
            
            if file_size_mb > max_size_mb:
                result["errors"].append(f"파일 크기가 {max_size_mb}MB를 초과합니다. (현재: {file_size_mb:.2f}MB)")
                result["valid"] = False
            
            # MIME 타입 확인
            mime_type, _ = mimetypes.guess_type(str(file_path))
            
            # 파일 정보 수집
            result["file_info"] = {
                "name": file_path.name,
                "size": file_size,
                "size_mb": round(file_size_mb, 2),
                "extension": file_path.suffix.lower(),
                "mime_type": mime_type
            }
            
            # 경고 사항
            if file_size_mb > max_size_mb * 0.8:
                result["warnings"].append(f"파일 크기가 큽니다. ({file_size_mb:.2f}MB) 처리 시간이 오래 걸릴 수 있습니다.")
            
            return result
            
        except Exception as e:
            logger.error(f"파일 유효성 검사 오류: {str(e)}")
            result["errors"].append(f"파일 유효성 검사 중 오류가 발생했습니다: {str(e)}")
            result["valid"] = False
            return result
    
    @classmethod
    def validate_filename(cls, filename: str) -> Dict[str, Any]:
        """파일명 유효성 검사"""
        result = {
            "valid": True,
            "errors": [],
            "warnings": []
        }
        
        try:
            # 파일명 길이 확인
            if len(filename) > 255:
                result["errors"].append("파일명이 너무 깁니다. (최대 255자)")
                result["valid"] = False
            
            # 특수문자 확인
            invalid_chars = r'[<>:"/\\|?*]'
            if re.search(invalid_chars, filename):
                result["errors"].append("파일명에 허용되지 않는 문자가 포함되어 있습니다.")
                result["valid"] = False
            
            # 예약어 확인 (Windows)
            reserved_names = ['CON', 'PRN', 'AUX', 'NUL', 'COM1', 'COM2', 'COM3', 'COM4', 'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1', 'LPT2', 'LPT3', 'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9']
            name_without_ext = Path(filename).stem.upper()
            if name_without_ext in reserved_names:
                result["errors"].append("예약된 파일명은 사용할 수 없습니다.")
                result["valid"] = False
            
            # 한글 파일명 확인
            if re.search(r'[가-힣]', filename):
                result["warnings"].append("한글 파일명은 일부 시스템에서 문제가 발생할 수 있습니다.")
            
            return result
            
        except Exception as e:
            logger.error(f"파일명 유효성 검사 오류: {str(e)}")
            result["errors"].append(f"파일명 유효성 검사 중 오류가 발생했습니다: {str(e)}")
            result["valid"] = False
            return result

class TextValidator:
    """텍스트 유효성 검사"""
    
    @classmethod
    def validate_question(cls, question: str) -> Dict[str, Any]:
        """질문 텍스트 유효성 검사"""
        result = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "question_info": {}
        }
        
        try:
            # 빈 문자열 확인
            if not question or not question.strip():
                result["errors"].append("질문을 입력해주세요.")
                result["valid"] = False
                return result
            
            question = question.strip()
            
            # 길이 확인
            if len(question) < 5:
                result["warnings"].append("질문이 너무 짧습니다. 더 구체적으로 작성해주세요.")
            
            if len(question) > 1000:
                result["warnings"].append("질문이 너무 깁니다. 간단히 요약해주세요.")
            
            # 문자 통계
            korean_count = len(re.findall(r'[가-힣]', question))
            english_count = len(re.findall(r'[a-zA-Z]', question))
            number_count = len(re.findall(r'\d', question))
            
            result["question_info"] = {
                "length": len(question),
                "korean_chars": korean_count,
                "english_chars": english_count,
                "number_chars": number_count,
                "has_question_mark": "?" in question or "？" in question
            }
            
            # 질문 형식 확인
            if not result["question_info"]["has_question_mark"] and len(question) > 20:
                result["warnings"].append("질문 형식이 아닌 것 같습니다. 질문 형식으로 작성해주세요.")
            
            return result
            
        except Exception as e:
            logger.error(f"질문 유효성 검사 오류: {str(e)}")
            result["errors"].append(f"질문 유효성 검사 중 오류가 발생했습니다: {str(e)}")
            result["valid"] = False
            return result
    
    @classmethod
    def sanitize_text(cls, text: str) -> str:
        """텍스트 정리"""
        try:
            if not text:
                return ""
            
            # 공백 정리
            text = re.sub(r'\s+', ' ', text.strip())
            
            # HTML 태그 제거
            text = re.sub(r'<[^>]+>', '', text)
            
            # 특수 문자 정리
            text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
            
            return text
            
        except Exception as e:
            logger.error(f"텍스트 정리 오류: {str(e)}")
            return text

class ConfigValidator:
    """설정 유효성 검사"""
    
    @classmethod
    def validate_url(cls, url: str) -> bool:
        """URL 유효성 검사"""
        try:
            url_pattern = re.compile(
                r'^https?://'  # http:// 또는 https://
                r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,6}\.?|'  # 도메인
                r'localhost|'  # localhost
                r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # IP 주소
                r'(?::\d+)?'  # 포트
                r'(?:/?|[/?]\S+)$', re.IGNORECASE)
            
            return bool(url_pattern.match(url))
            
        except Exception:
            return False
    
    @classmethod
    def validate_port(cls, port: int) -> bool:
        """포트 번호 유효성 검사"""
        return 1 <= port <= 65535
    
    @classmethod
    def validate_api_key(cls, api_key: str) -> Dict[str, Any]:
        """API 키 유효성 검사"""
        result = {
            "valid": True,
            "errors": [],
            "warnings": []
        }
        
        try:
            if not api_key or not api_key.strip():
                result["errors"].append("API 키가 비어있습니다.")
                result["valid"] = False
                return result
            
            api_key = api_key.strip()
            
            # 길이 확인
            if len(api_key) < 10:
                result["warnings"].append("API 키가 너무 짧습니다.")
            
            # 패턴 확인 (일반적인 API 키 형식)
            if not re.match(r'^[a-zA-Z0-9\-_\.]+$', api_key):
                result["warnings"].append("API 키 형식이 일반적이지 않습니다.")
            
            return result
            
        except Exception as e:
            logger.error(f"API 키 유효성 검사 오류: {str(e)}")
            result["errors"].append(f"API 키 유효성 검사 중 오류가 발생했습니다: {str(e)}")
            result["valid"] = False
            return result