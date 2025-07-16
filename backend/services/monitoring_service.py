import os
import psutil
import json
import requests
from pathlib import Path
from typing import Dict, Any, List
import logging
from datetime import datetime
import shutil

from .file_upload_service import FileUploadService
from .qa_service import QAService
from .image_processing_service import ImageProcessingService

logger = logging.getLogger(__name__)

class MonitoringService:
    def __init__(self):
        self.upload_dir = Path("uploads")
        self.vector_index_dir = Path("vector_index")
        self.ollama_base_url = "http://10.250.141.23:11434"
        
        # 서비스 인스턴스 (circular import 방지를 위해 lazy loading)
        self._file_upload_service = None
        self._qa_service = None
        self._image_service = None
        
    def _get_file_upload_service(self):
        """파일 업로드 서비스 lazy loading"""
        if self._file_upload_service is None:
            self._file_upload_service = FileUploadService()
        return self._file_upload_service
    
    def _get_image_service(self):
        """이미지 처리 서비스 lazy loading"""
        if self._image_service is None:
            self._image_service = ImageProcessingService()
        return self._image_service
    
    async def get_system_status(self) -> Dict[str, Any]:
        """시스템 전체 상태 조회"""
        try:
            # 시스템 리소스 정보
            system_resources = self._get_system_resources()
            
            # 파일 업로드 통계
            file_statistics = self._get_file_statistics()
            
            # 벡터 DB 정보
            vector_db_info = self._get_file_upload_service().get_vector_db_info()
            
            # LLM 서버 상태
            llm_server_status = await self._check_llm_server_status()
            
            # 이미지 통계
            image_statistics = self._get_image_service().get_image_statistics()
            
            # 디스크 사용량 (프로젝트 디렉토리)
            disk_usage = self._get_project_disk_usage()
            
            return {
                "timestamp": datetime.now().isoformat(),
                "system_resources": system_resources,
                "file_statistics": file_statistics,
                "vector_db_info": vector_db_info,
                "llm_server_status": llm_server_status,
                "image_statistics": image_statistics,
                "disk_usage": disk_usage
            }
            
        except Exception as e:
            logger.error(f"시스템 상태 조회 오류: {str(e)}")
            return {
                "timestamp": datetime.now().isoformat(),
                "error": str(e),
                "system_resources": self._get_fallback_system_resources(),
                "file_statistics": {},
                "vector_db_info": {},
                "llm_server_status": {"status": "unknown"},
                "image_statistics": {},
                "disk_usage": {}
            }
    
    def _get_system_resources(self) -> Dict[str, Any]:
        """시스템 리소스 정보 조회"""
        try:
            # CPU 사용률
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_count = psutil.cpu_count()
            
            # 메모리 사용률
            memory = psutil.virtual_memory()
            memory_percent = memory.percent
            memory_total = memory.total
            memory_used = memory.used
            memory_available = memory.available
            
            # 디스크 사용률 (루트 디렉토리)
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            disk_total = disk.total
            disk_used = disk.used
            disk_free = disk.free
            
            # 네트워크 정보
            network = psutil.net_io_counters()
            
            return {
                "cpu": {
                    "usage_percent": cpu_percent,
                    "count": cpu_count
                },
                "memory": {
                    "usage_percent": memory_percent,
                    "total": memory_total,
                    "used": memory_used,
                    "available": memory_available
                },
                "disk": {
                    "usage_percent": disk_percent,
                    "total": disk_total,
                    "used": disk_used,
                    "free": disk_free
                },
                "network": {
                    "bytes_sent": network.bytes_sent,
                    "bytes_recv": network.bytes_recv,
                    "packets_sent": network.packets_sent,
                    "packets_recv": network.packets_recv
                }
            }
            
        except Exception as e:
            logger.error(f"시스템 리소스 조회 오류: {str(e)}")
            return self._get_fallback_system_resources()
    
    def _get_fallback_system_resources(self) -> Dict[str, Any]:
        """시스템 리소스 조회 실패 시 대체 정보"""
        return {
            "cpu": {"usage_percent": 0, "count": 0},
            "memory": {"usage_percent": 0, "total": 0, "used": 0, "available": 0},
            "disk": {"usage_percent": 0, "total": 0, "used": 0, "free": 0},
            "network": {"bytes_sent": 0, "bytes_recv": 0, "packets_sent": 0, "packets_recv": 0}
        }
    
    def _get_file_statistics(self) -> Dict[str, Any]:
        """파일 업로드 통계 조회"""
        try:
            stats = {
                "total_files": 0,
                "total_size": 0,
                "files_by_date": {},
                "average_file_size": 0,
                "largest_file": None,
                "smallest_file": None,
                "files_info": []
            }
            
            if not self.upload_dir.exists():
                return stats
            
            file_sizes = []
            files_info = []
            
            for pdf_file in self.upload_dir.glob("*.pdf"):
                try:
                    file_stat = pdf_file.stat()
                    file_size = file_stat.st_size
                    file_date = datetime.fromtimestamp(file_stat.st_mtime).strftime('%Y-%m-%d')
                    
                    file_sizes.append(file_size)
                    files_info.append({
                        "filename": pdf_file.name,
                        "size": file_size,
                        "upload_date": file_date,
                        "modification_time": datetime.fromtimestamp(file_stat.st_mtime).isoformat()
                    })
                    
                    # 날짜별 통계
                    if file_date not in stats["files_by_date"]:
                        stats["files_by_date"][file_date] = {"count": 0, "total_size": 0}
                    stats["files_by_date"][file_date]["count"] += 1
                    stats["files_by_date"][file_date]["total_size"] += file_size
                    
                except Exception as e:
                    logger.error(f"파일 정보 조회 오류 {pdf_file}: {str(e)}")
                    continue
            
            stats["total_files"] = len(file_sizes)
            stats["total_size"] = sum(file_sizes)
            stats["files_info"] = files_info
            
            if file_sizes:
                stats["average_file_size"] = sum(file_sizes) / len(file_sizes)
                
                # 최대/최소 파일 정보
                max_size = max(file_sizes)
                min_size = min(file_sizes)
                
                for file_info in files_info:
                    if file_info["size"] == max_size:
                        stats["largest_file"] = file_info
                    if file_info["size"] == min_size:
                        stats["smallest_file"] = file_info
            
            return stats
            
        except Exception as e:
            logger.error(f"파일 통계 조회 오류: {str(e)}")
            return {
                "total_files": 0,
                "total_size": 0,
                "files_by_date": {},
                "average_file_size": 0,
                "largest_file": None,
                "smallest_file": None,
                "files_info": []
            }
    
    def _get_project_disk_usage(self) -> Dict[str, Any]:
        """프로젝트 디렉토리 디스크 사용량 조회"""
        try:
            usage = {
                "upload_dir": 0,
                "vector_index_dir": 0,
                "total_project_size": 0,
                "details": {}
            }
            
            # 업로드 디렉토리 크기
            if self.upload_dir.exists():
                upload_size = sum(f.stat().st_size for f in self.upload_dir.rglob('*') if f.is_file())
                usage["upload_dir"] = upload_size
                usage["details"]["upload_files"] = len(list(self.upload_dir.glob("*.pdf")))
            
            # 벡터 인덱스 디렉토리 크기
            if self.vector_index_dir.exists():
                vector_size = sum(f.stat().st_size for f in self.vector_index_dir.rglob('*') if f.is_file())
                usage["vector_index_dir"] = vector_size
                usage["details"]["vector_files"] = len(list(self.vector_index_dir.glob("*")))
            
            usage["total_project_size"] = usage["upload_dir"] + usage["vector_index_dir"]
            
            return usage
            
        except Exception as e:
            logger.error(f"프로젝트 디스크 사용량 조회 오류: {str(e)}")
            return {
                "upload_dir": 0,
                "vector_index_dir": 0,
                "total_project_size": 0,
                "details": {}
            }
    
    async def _check_llm_server_status(self) -> Dict[str, Any]:
        """LLM 서버 상태 확인"""
        try:
            # 서버 연결 테스트
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=5)
            
            if response.status_code == 200:
                models = response.json().get("models", [])
                
                # 사용 중인 모델 상태 확인
                llm_model = "orieg/gemma3-tools:27b"
                embedding_model = "hf.co/Qwen/Qwen3-Embedding-8B-GGUF:Q4_K_M"
                
                available_models = [model.get("name", "") for model in models]
                
                return {
                    "status": "online",
                    "server_url": self.ollama_base_url,
                    "response_time": response.elapsed.total_seconds(),
                    "available_models": available_models,
                    "llm_model_available": llm_model in available_models,
                    "embedding_model_available": embedding_model in available_models,
                    "total_models": len(models)
                }
            else:
                return {
                    "status": "error",
                    "server_url": self.ollama_base_url,
                    "error_code": response.status_code,
                    "error_message": f"HTTP {response.status_code}"
                }
                
        except requests.exceptions.Timeout:
            return {
                "status": "timeout",
                "server_url": self.ollama_base_url,
                "error_message": "Connection timeout"
            }
        except requests.exceptions.ConnectionError:
            return {
                "status": "offline",
                "server_url": self.ollama_base_url,
                "error_message": "Connection refused"
            }
        except Exception as e:
            return {
                "status": "error",
                "server_url": self.ollama_base_url,
                "error_message": str(e)
            }
    
    def get_health_check(self) -> Dict[str, Any]:
        """시스템 헬스 체크"""
        try:
            health = {
                "timestamp": datetime.now().isoformat(),
                "status": "healthy",
                "checks": {}
            }
            
            # 디렉토리 존재 확인
            health["checks"]["upload_dir"] = self.upload_dir.exists()
            health["checks"]["vector_index_dir"] = self.vector_index_dir.exists()
            
            # 메모리 사용량 확인 (80% 이상 시 warning)
            memory = psutil.virtual_memory()
            health["checks"]["memory_usage"] = memory.percent < 80
            
            # 디스크 사용량 확인 (90% 이상 시 warning)
            disk = psutil.disk_usage('/')
            disk_percent = (disk.used / disk.total) * 100
            health["checks"]["disk_usage"] = disk_percent < 90
            
            # 전체 상태 판단
            if not all(health["checks"].values()):
                health["status"] = "warning"
            
            return health
            
        except Exception as e:
            logger.error(f"헬스 체크 오류: {str(e)}")
            return {
                "timestamp": datetime.now().isoformat(),
                "status": "error",
                "error": str(e),
                "checks": {}
            }
    
    def get_system_info(self) -> Dict[str, Any]:
        """시스템 정보 조회"""
        try:
            # Python 정보
            import sys
            python_version = sys.version
            
            # 시스템 기본 정보
            try:
                uname = os.uname()
                system_info = {
                    "os": uname.sysname,
                    "kernel": uname.release,
                    "architecture": uname.machine,
                    "hostname": uname.nodename
                }
            except:
                system_info = {
                    "os": "unknown",
                    "kernel": "unknown",
                    "architecture": "unknown",
                    "hostname": "unknown"
                }
            
            # 패키지 정보
            installed_packages = []
            try:
                import pkg_resources
                for d in pkg_resources.working_set:
                    try:
                        installed_packages.append(f"{d.project_name}=={d.version}")
                    except:
                        continue
            except:
                installed_packages = []
            
            return {
                "system": system_info,
                "python": {
                    "version": python_version,
                    "executable": sys.executable
                },
                "project": {
                    "working_directory": os.getcwd(),
                    "upload_directory": str(self.upload_dir.absolute()),
                    "vector_index_directory": str(self.vector_index_dir.absolute())
                },
                "installed_packages": installed_packages[:20]  # 상위 20개만 표시
            }
            
        except Exception as e:
            logger.error(f"시스템 정보 조회 오류: {str(e)}")
            return {
                "system": {},
                "python": {},
                "project": {},
                "installed_packages": [],
                "error": str(e)
            }
    
    def cleanup_old_files(self, days: int = 30) -> Dict[str, Any]:
        """오래된 파일 정리"""
        try:
            from datetime import timedelta
            
            cutoff_date = datetime.now() - timedelta(days=days)
            cleaned_files = []
            total_size_freed = 0
            
            # 업로드 디렉토리 정리
            if self.upload_dir.exists():
                for pdf_file in self.upload_dir.glob("*.pdf"):
                    try:
                        file_stat = pdf_file.stat()
                        file_date = datetime.fromtimestamp(file_stat.st_mtime)
                        
                        if file_date < cutoff_date:
                            file_size = file_stat.st_size
                            pdf_file.unlink()
                            
                            # 관련 벡터 파일들도 삭제
                            file_stem = pdf_file.stem
                            for related_file in self.vector_index_dir.glob(f"{file_stem}*"):
                                related_file.unlink()
                            
                            cleaned_files.append({
                                "filename": pdf_file.name,
                                "size": file_size,
                                "date": file_date.isoformat()
                            })
                            total_size_freed += file_size
                            
                    except Exception as e:
                        logger.error(f"파일 정리 오류 {pdf_file}: {str(e)}")
                        continue
            
            return {
                "cleaned_files": cleaned_files,
                "total_files_cleaned": len(cleaned_files),
                "total_size_freed": total_size_freed,
                "cutoff_date": cutoff_date.isoformat()
            }
            
        except Exception as e:
            logger.error(f"파일 정리 오류: {str(e)}")
            return {
                "cleaned_files": [],
                "total_files_cleaned": 0,
                "total_size_freed": 0,
                "error": str(e)
            } 