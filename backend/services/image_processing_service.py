import os
import json
import base64
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import logging
from io import BytesIO

import fitz  # PyMuPDF
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import requests

logger = logging.getLogger(__name__)

class ImageProcessingService:
    def __init__(self):
        self.vector_index_dir = Path("vector_index")
        self.vector_index_dir.mkdir(exist_ok=True)
        
        # OCR 설정
        self.ocr_config = '--oem 3 --psm 6 -l eng+kor'
        
        # 이미지 타입 분류 키워드
        self.image_type_keywords = {
            "table": ["table", "열", "행", "cell", "thead", "tbody", "grid"],
            "diagram": ["diagram", "flowchart", "process", "flow", "workflow", "다이어그램"],
            "graph": ["graph", "chart", "plot", "axis", "legend", "그래프", "차트"],
            "screenshot": ["screenshot", "capture", "screen", "window", "캡처", "스크린샷"]
        }
        
    async def extract_images_from_pdf(self, file_path: Path) -> List[Dict[str, Any]]:
        """PDF에서 이미지 추출"""
        images_data = []
        
        try:
            doc = fitz.open(str(file_path))
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                
                # 페이지에서 이미지 추출
                image_list = page.get_images(full=True)
                
                for img_index, img in enumerate(image_list):
                    try:
                        # 이미지 데이터 추출
                        xref = img[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # 이미지 ID 생성
                        image_id = f"{file_path.stem}_page{page_num}_img{img_index}"
                        
                        # PIL 이미지로 변환
                        pil_image = Image.open(BytesIO(image_bytes))
                        
                        # 이미지 전처리
                        processed_image = self._preprocess_image(pil_image)
                        
                        # OCR 텍스트 추출
                        ocr_text = self._extract_ocr_text(processed_image)
                        
                        # 이미지 타입 분류
                        image_type = self._classify_image_type(ocr_text, pil_image)
                        
                        # 이미지 캡션 생성
                        caption = self._generate_image_caption(ocr_text, image_type, page_num)
                        
                        # Base64 인코딩
                        base64_data = self._encode_image_to_base64(pil_image)
                        
                        images_data.append({
                            "image_id": image_id,
                            "filename": file_path.name,
                            "page_number": page_num + 1,
                            "image_type": image_type,
                            "caption": caption,
                            "ocr_text": ocr_text,
                            "base64_data": base64_data,
                            "image_format": image_ext,
                            "image_size": pil_image.size
                        })
                        
                    except Exception as e:
                        logger.error(f"이미지 처리 오류 (페이지 {page_num}, 이미지 {img_index}): {str(e)}")
                        continue
            
            doc.close()
            
            # 이미지 메타데이터 저장
            if images_data:
                self._save_images_metadata(file_path, images_data)
            
            logger.info(f"이미지 추출 완료: {file_path.name}, 총 {len(images_data)}개")
            
            return images_data
            
        except Exception as e:
            logger.error(f"PDF 이미지 추출 오류: {str(e)}")
            return []
    
    def _preprocess_image(self, image: Image.Image) -> Image.Image:
        """이미지 전처리"""
        try:
            # RGB 모드로 변환
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # 이미지 크기 조정 (너무 작은 이미지는 확대)
            width, height = image.size
            if width < 100 or height < 100:
                scale_factor = max(100 / width, 100 / height)
                new_width = int(width * scale_factor)
                new_height = int(height * scale_factor)
                image = image.resize((new_width, new_height))
            
            # 대비 향상
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.2)
            
            # 선명도 향상
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.1)
            
            # 노이즈 제거
            image = image.filter(ImageFilter.MedianFilter(size=3))
            
            return image
            
        except Exception as e:
            logger.error(f"이미지 전처리 오류: {str(e)}")
            return image
    
    def _extract_ocr_text(self, image: Image.Image) -> str:
        """OCR 텍스트 추출"""
        try:
            # PIL 이미지를 OpenCV 형식으로 변환
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # 그레이스케일 변환
            gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
            
            # 이진화
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # OCR 수행
            ocr_text = pytesseract.image_to_string(binary, config=self.ocr_config)
            
            # 텍스트 정리
            cleaned_text = self._clean_ocr_text(ocr_text)
            
            return cleaned_text
            
        except Exception as e:
            logger.error(f"OCR 텍스트 추출 오류: {str(e)}")
            return ""
    
    def _clean_ocr_text(self, text: str) -> str:
        """OCR 텍스트 정리"""
        if not text:
            return ""
        
        # 공백과 줄바꿈 정리
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line and len(line) > 1:  # 너무 짧은 줄은 제외
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _classify_image_type(self, ocr_text: str, image: Image.Image) -> str:
        """이미지 타입 분류"""
        text_lower = ocr_text.lower()
        
        # 키워드 기반 분류
        for image_type, keywords in self.image_type_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return image_type
        
        # 이미지 특성 기반 분류
        width, height = image.size
        aspect_ratio = width / height
        
        # 테이블 형태의 이미지 (가로로 긴 형태)
        if aspect_ratio > 1.5 and self._has_table_structure(ocr_text):
            return "table"
        
        # 그래프 형태의 이미지
        if self._has_graph_structure(ocr_text):
            return "graph"
        
        # 기본값
        return "diagram"
    
    def _has_table_structure(self, text: str) -> bool:
        """테이블 구조 검사"""
        lines = text.split('\n')
        if len(lines) < 3:
            return False
        
        # 숫자가 많은 줄이 있는지 확인
        numeric_lines = 0
        for line in lines:
            if len([c for c in line if c.isdigit()]) > 3:
                numeric_lines += 1
        
        return numeric_lines >= 2
    
    def _has_graph_structure(self, text: str) -> bool:
        """그래프 구조 검사"""
        graph_indicators = ['%', '증가', '감소', '년', '월', '일', 'year', 'month', 'day']
        text_lower = text.lower()
        
        for indicator in graph_indicators:
            if indicator in text_lower:
                return True
        
        return False
    
    def _generate_image_caption(self, ocr_text: str, image_type: str, page_number: int) -> str:
        """이미지 캡션 생성"""
        try:
            # 타입별 캡션 생성
            if image_type == "table":
                caption = f"페이지 {page_number}의 테이블"
            elif image_type == "graph":
                caption = f"페이지 {page_number}의 그래프"
            elif image_type == "diagram":
                caption = f"페이지 {page_number}의 다이어그램"
            elif image_type == "screenshot":
                caption = f"페이지 {page_number}의 스크린샷"
            else:
                caption = f"페이지 {page_number}의 이미지"
            
            # OCR 텍스트가 있으면 추가 정보 포함
            if ocr_text:
                first_line = ocr_text.split('\n')[0][:50]
                if first_line:
                    caption += f" - {first_line}"
            
            return caption
            
        except Exception as e:
            logger.error(f"캡션 생성 오류: {str(e)}")
            return f"페이지 {page_number}의 이미지"
    
    def _encode_image_to_base64(self, image: Image.Image) -> str:
        """이미지를 Base64로 인코딩"""
        try:
            # 이미지 크기 조정 (너무 큰 이미지는 축소)
            max_size = 800
            width, height = image.size
            if width > max_size or height > max_size:
                scale = min(max_size / width, max_size / height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = image.resize((new_width, new_height))
            
            # BytesIO를 사용하여 이미지를 메모리에 저장
            buffer = BytesIO()
            image.save(buffer, format='PNG')
            buffer.seek(0)
            
            # Base64 인코딩
            image_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            return f"data:image/png;base64,{image_base64}"
            
        except Exception as e:
            logger.error(f"Base64 인코딩 오류: {str(e)}")
            return ""
    
    def _save_images_metadata(self, file_path: Path, images_data: List[Dict[str, Any]]):
        """이미지 메타데이터 저장"""
        try:
            metadata_file = self.vector_index_dir / f"{file_path.stem}_images.json"
            
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(images_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"이미지 메타데이터 저장: {metadata_file}")
            
        except Exception as e:
            logger.error(f"이미지 메타데이터 저장 오류: {str(e)}")
    
    async def get_file_images(self, filename: str) -> List[Dict[str, Any]]:
        """파일의 모든 이미지 정보 조회"""
        try:
            file_stem = Path(filename).stem
            images_file = self.vector_index_dir / f"{file_stem}_images.json"
            
            if not images_file.exists():
                return []
            
            with open(images_file, 'r', encoding='utf-8') as f:
                images_data = json.load(f)
            
            return images_data
            
        except Exception as e:
            logger.error(f"파일 이미지 조회 오류: {str(e)}")
            return []
    
    async def get_all_images(self) -> List[Dict[str, Any]]:
        """모든 파일의 이미지 정보 조회"""
        try:
            all_images = []
            
            for images_file in self.vector_index_dir.glob("*_images.json"):
                try:
                    with open(images_file, 'r', encoding='utf-8') as f:
                        images_data = json.load(f)
                    all_images.extend(images_data)
                except Exception as e:
                    logger.error(f"이미지 파일 읽기 오류 {images_file}: {str(e)}")
                    continue
            
            return all_images
            
        except Exception as e:
            logger.error(f"전체 이미지 조회 오류: {str(e)}")
            return []
    
    async def generate_image_preview(self, filename: str) -> str:
        """이미지 미리보기 URL 생성"""
        try:
            # 실제 구현에서는 이미지 서버나 스토리지 URL을 반환
            # 여기서는 간단히 Base64 데이터를 반환
            images = await self.get_file_images(filename)
            if images:
                return images[0].get("base64_data", "")
            return ""
            
        except Exception as e:
            logger.error(f"이미지 미리보기 생성 오류: {str(e)}")
            return ""
    
    def get_image_statistics(self) -> Dict[str, Any]:
        """이미지 통계 정보 조회"""
        try:
            stats = {
                "total_images": 0,
                "images_by_type": {},
                "images_by_file": {}
            }
            
            for images_file in self.vector_index_dir.glob("*_images.json"):
                try:
                    with open(images_file, 'r', encoding='utf-8') as f:
                        images_data = json.load(f)
                    
                    file_stem = images_file.stem.replace("_images", "")
                    stats["images_by_file"][f"{file_stem}.pdf"] = len(images_data)
                    stats["total_images"] += len(images_data)
                    
                    for image_data in images_data:
                        image_type = image_data.get("image_type", "unknown")
                        stats["images_by_type"][image_type] = stats["images_by_type"].get(image_type, 0) + 1
                        
                except Exception as e:
                    logger.error(f"이미지 통계 파일 읽기 오류 {images_file}: {str(e)}")
                    continue
            
            return stats
            
        except Exception as e:
            logger.error(f"이미지 통계 조회 오류: {str(e)}")
            return {
                "total_images": 0,
                "images_by_type": {},
                "images_by_file": {}
            } 