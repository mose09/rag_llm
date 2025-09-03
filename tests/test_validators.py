import pytest
import tempfile
from pathlib import Path

from backend.utils.validators import FileValidator, TextValidator, ConfigValidator, ValidationError

class TestFileValidator:
    """FileValidator 테스트"""
    
    def test_validate_filename_valid(self):
        """유효한 파일명 테스트"""
        result = FileValidator.validate_filename("test.pdf")
        
        assert result["valid"] is True
        assert len(result["errors"]) == 0
    
    def test_validate_filename_invalid_chars(self):
        """유효하지 않은 문자가 포함된 파일명 테스트"""
        result = FileValidator.validate_filename("test<>:file.pdf")
        
        assert result["valid"] is False
        assert any("허용되지 않는 문자" in error for error in result["errors"])
    
    def test_validate_filename_too_long(self):
        """너무 긴 파일명 테스트"""
        long_filename = "a" * 300 + ".pdf"
        result = FileValidator.validate_filename(long_filename)
        
        assert result["valid"] is False
        assert any("너무 깁니다" in error for error in result["errors"])
    
    def test_validate_filename_reserved_name(self):
        """예약된 파일명 테스트"""
        result = FileValidator.validate_filename("CON.pdf")
        
        assert result["valid"] is False
        assert any("예약된 파일명" in error for error in result["errors"])
    
    def test_validate_filename_korean_warning(self):
        """한글 파일명 경고 테스트"""
        result = FileValidator.validate_filename("한글파일명.pdf")
        
        assert result["valid"] is True
        assert any("한글 파일명" in warning for warning in result["warnings"])
    
    def test_validate_file_not_exists(self):
        """존재하지 않는 파일 테스트"""
        non_existent_file = Path("non_existent_file.pdf")
        result = FileValidator.validate_file(non_existent_file)
        
        assert result["valid"] is False
        assert any("존재하지 않습니다" in error for error in result["errors"])
    
    def test_validate_file_invalid_extension(self):
        """유효하지 않은 확장자 테스트"""
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            
            result = FileValidator.validate_file(tmp_path)
            
            assert result["valid"] is False
            assert any("지원하지 않는 파일 형식" in error for error in result["errors"])
            
            tmp_path.unlink()  # 정리
    
    def test_validate_file_too_large(self):
        """너무 큰 파일 테스트"""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            # 1MB 크기의 파일 생성
            tmp.write(b"0" * (1024 * 1024))
            tmp_path = Path(tmp.name)
            
            result = FileValidator.validate_file(tmp_path, max_size_mb=0.5)  # 0.5MB 제한
            
            assert result["valid"] is False
            assert any("파일 크기가" in error and "초과합니다" in error for error in result["errors"])
            
            tmp_path.unlink()  # 정리
    
    def test_validate_file_success(self):
        """유효한 파일 테스트"""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(b"test pdf content")
            tmp_path = Path(tmp.name)
            
            result = FileValidator.validate_file(tmp_path)
            
            assert result["valid"] is True
            assert len(result["errors"]) == 0
            assert "file_info" in result
            assert result["file_info"]["extension"] == ".pdf"
            
            tmp_path.unlink()  # 정리

class TestTextValidator:
    """TextValidator 테스트"""
    
    def test_validate_question_empty(self):
        """빈 질문 테스트"""
        result = TextValidator.validate_question("")
        
        assert result["valid"] is False
        assert any("질문을 입력해주세요" in error for error in result["errors"])
    
    def test_validate_question_whitespace_only(self):
        """공백만 있는 질문 테스트"""
        result = TextValidator.validate_question("   \n\t   ")
        
        assert result["valid"] is False
        assert any("질문을 입력해주세요" in error for error in result["errors"])
    
    def test_validate_question_too_short(self):
        """너무 짧은 질문 테스트"""
        result = TextValidator.validate_question("짧음")
        
        assert result["valid"] is True  # 유효하지만 경고
        assert any("너무 짧습니다" in warning for warning in result["warnings"])
    
    def test_validate_question_too_long(self):
        """너무 긴 질문 테스트"""
        long_question = "질문" * 500  # 1000자 초과
        result = TextValidator.validate_question(long_question)
        
        assert result["valid"] is True  # 유효하지만 경고
        assert any("너무 깁니다" in warning for warning in result["warnings"])
    
    def test_validate_question_valid(self):
        """유효한 질문 테스트"""
        result = TextValidator.validate_question("민법 제50조에 대해 설명해주세요?")
        
        assert result["valid"] is True
        assert len(result["errors"]) == 0
        assert result["question_info"]["has_question_mark"] is True
        assert result["question_info"]["korean_chars"] > 0
    
    def test_validate_question_no_question_mark(self):
        """물음표가 없는 긴 질문 테스트"""
        result = TextValidator.validate_question("민법 제50조에 대해 자세히 알려주세요")
        
        assert result["valid"] is True
        assert any("질문 형식이 아닌 것 같습니다" in warning for warning in result["warnings"])
    
    def test_sanitize_text_html_tags(self):
        """HTML 태그 제거 테스트"""
        dirty_text = "<script>alert('xss')</script>안녕하세요<br>반갑습니다"
        cleaned = TextValidator.sanitize_text(dirty_text)
        
        assert "<script>" not in cleaned
        assert "<br>" not in cleaned
        assert "안녕하세요" in cleaned
        assert "반갑습니다" in cleaned
    
    def test_sanitize_text_whitespace(self):
        """공백 정리 테스트"""
        text_with_spaces = "안녕하세요    \n\n    반갑습니다   \t   "
        cleaned = TextValidator.sanitize_text(text_with_spaces)
        
        assert cleaned == "안녕하세요 반갑습니다"
    
    def test_sanitize_text_empty(self):
        """빈 텍스트 정리 테스트"""
        result = TextValidator.sanitize_text("")
        assert result == ""
        
        result = TextValidator.sanitize_text(None)
        assert result == ""

class TestConfigValidator:
    """ConfigValidator 테스트"""
    
    def test_validate_url_valid_http(self):
        """유효한 HTTP URL 테스트"""
        assert ConfigValidator.validate_url("http://localhost:8000") is True
        assert ConfigValidator.validate_url("http://example.com") is True
        assert ConfigValidator.validate_url("http://192.168.1.1:3000") is True
    
    def test_validate_url_valid_https(self):
        """유효한 HTTPS URL 테스트"""
        assert ConfigValidator.validate_url("https://example.com") is True
        assert ConfigValidator.validate_url("https://api.example.com/v1") is True
    
    def test_validate_url_invalid(self):
        """유효하지 않은 URL 테스트"""
        assert ConfigValidator.validate_url("invalid-url") is False
        assert ConfigValidator.validate_url("ftp://example.com") is False
        assert ConfigValidator.validate_url("") is False
        assert ConfigValidator.validate_url("http://") is False
    
    def test_validate_port_valid(self):
        """유효한 포트 번호 테스트"""
        assert ConfigValidator.validate_port(80) is True
        assert ConfigValidator.validate_port(443) is True
        assert ConfigValidator.validate_port(8000) is True
        assert ConfigValidator.validate_port(65535) is True
    
    def test_validate_port_invalid(self):
        """유효하지 않은 포트 번호 테스트"""
        assert ConfigValidator.validate_port(0) is False
        assert ConfigValidator.validate_port(-1) is False
        assert ConfigValidator.validate_port(65536) is False
        assert ConfigValidator.validate_port(70000) is False
    
    def test_validate_api_key_empty(self):
        """빈 API 키 테스트"""
        result = ConfigValidator.validate_api_key("")
        
        assert result["valid"] is False
        assert any("비어있습니다" in error for error in result["errors"])
    
    def test_validate_api_key_whitespace_only(self):
        """공백만 있는 API 키 테스트"""
        result = ConfigValidator.validate_api_key("   \n   ")
        
        assert result["valid"] is False
        assert any("비어있습니다" in error for error in result["errors"])
    
    def test_validate_api_key_too_short(self):
        """너무 짧은 API 키 테스트"""
        result = ConfigValidator.validate_api_key("abc123")
        
        assert result["valid"] is True  # 유효하지만 경고
        assert any("너무 짧습니다" in warning for warning in result["warnings"])
    
    def test_validate_api_key_invalid_format(self):
        """유효하지 않은 형식의 API 키 테스트"""
        result = ConfigValidator.validate_api_key("api-key-with-spaces and symbols!")
        
        assert result["valid"] is True  # 유효하지만 경고
        assert any("형식이 일반적이지 않습니다" in warning for warning in result["warnings"])
    
    def test_validate_api_key_valid(self):
        """유효한 API 키 테스트"""
        result = ConfigValidator.validate_api_key("AIzaSyC1234567890abcdefghijklmnop")
        
        assert result["valid"] is True
        assert len(result["errors"]) == 0
        assert len(result["warnings"]) == 0

if __name__ == "__main__":
    pytest.main([__file__])