# 문서별 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/document-agent")
async def qa_document_agent_post(request: QARequest):
    """문서별 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_document_agent(request.question)
        return result
    except Exception as e:
        logger.error(f"문서별 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 특정 문서 에이전트 질의응답 엔드포인트 (POST)
@api_router.post("/qa/document-agent/{document_name}")
async def qa_specific_document_agent_post(document_name: str, request: QARequest):
    """특정 문서 에이전트 질의응답 처리 (POST 방식)"""
    try:
        result = await qa_service.process_question_document_agent(request.question, document_name)
        return result
    except Exception as e:
        logger.error(f"특정 문서 에이전트 질의응답 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# 문서별 에이전트 상태 조회 엔드포인트
@api_router.get("/document-agents/status")
async def get_document_agents_status():
    """문서별 에이전트 상태 조회"""
    try:
        result = qa_service.get_document_agent_status()
        return result
    except Exception as e:
        logger.error(f"문서별 에이전트 상태 조회 오류: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

