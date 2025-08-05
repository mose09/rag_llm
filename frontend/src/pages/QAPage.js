import React, { useState, useEffect, useRef } from 'react';
import { Input, Button, Card, Avatar, Typography, Space, Modal, message, Spin, Switch, Progress, Collapse, Tag, Statistic, Row, Col, Select, Divider } from 'antd';
import { SendOutlined, UserOutlined, RobotOutlined, TeamOutlined, CheckCircleOutlined, ClockCircleOutlined, BarChartOutlined, BulbOutlined, FileTextOutlined, BookOutlined } from '@ant-design/icons';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';
import { useChat } from '../context/ChatContext';

const { TextArea } = Input;
const { Text, Title } = Typography;
const { Panel } = Collapse;
const { Option } = Select;

const QAPage = () => {
  const { messages, isLoading, setIsLoading, addMessage, clearMessages } = useChat();
  const [inputValue, setInputValue] = useState('');
  const [imageModal, setImageModal] = useState({ visible: false, src: '', alt: '' });
  const [multiAgentMode, setMultiAgentMode] = useState(false);
  const [documentAgentMode, setDocumentAgentMode] = useState(false);
  const [hybridMode, setHybridMode] = useState(false);
  const [typeAgentMode, setTypeAgentMode] = useState(false);
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [selectedDocumentType, setSelectedDocumentType] = useState(null);
  const [availableDocuments, setAvailableDocuments] = useState([]);
  const [documentTypes, setDocumentTypes] = useState([]);
  const [documentAgentStatus, setDocumentAgentStatus] = useState({});
  const [isMobile, setIsMobile] = useState(false);
  const [selectedLLMModel, setSelectedLLMModel] = useState("local_ollama");
  const [availableLLMModels, setAvailableLLMModels] = useState([]);
  const [llmModelsLoading, setLlmModelsLoading] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // 화면 크기 감지
  useEffect(() => {
    const handleResize = () => {
      setIsMobile(window.innerWidth <= 768);
    };

    handleResize();
    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  // 컴포넌트 마운트시 데이터 로드
  useEffect(() => {
    const fetchInitialData = async () => {
      try {
        setLlmModelsLoading(true);
        const [filesResponse, typesResponse, agentStatusResponse, llmModelsResponse] = await Promise.all([
          axios.get('/api/files'),
          axios.get('/api/document-types'),
          axios.get('/api/document-agents/status'),
          axios.get('/api/llm-models')
        ]);
        
        // 데이터 구조 확인 및 안전한 설정
        setAvailableDocuments(Array.isArray(filesResponse.data) ? filesResponse.data : filesResponse.data.files || []);
        setDocumentTypes(Array.isArray(typesResponse.data) ? typesResponse.data : typesResponse.data.document_types || []);
        setDocumentAgentStatus(agentStatusResponse.data || {});
        
        // LLM 모델 데이터 처리
        const llmModels = Array.isArray(llmModelsResponse.data) ? llmModelsResponse.data : llmModelsResponse.data.llm_models || [];
        console.log('LLM 모델 데이터:', llmModels);
        setAvailableLLMModels(llmModels);
      } catch (error) {
        console.error('Error fetching initial data:', error);
        // 오류 발생시 기본값 설정
        setAvailableDocuments([]);
        setDocumentTypes([]);
        setDocumentAgentStatus({});
        setAvailableLLMModels([]);
      } finally {
        setLlmModelsLoading(false);
      }
    };

    fetchInitialData();
  }, []);

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleSendMessage = async () => {
    if (!inputValue.trim() || isLoading) return;

    const userMessage = {
      type: 'user',
      content: inputValue,
      timestamp: new Date().toISOString()
    };

    addMessage(userMessage);
    setInputValue('');
    setIsLoading(true);

    try {
      let endpoint = '/api/qa';
      let payload = { question: inputValue, model_id: selectedLLMModel };

      if (typeAgentMode) {
        endpoint = '/api/qa/type-agent/' + (selectedDocumentType || 'auto');
        payload = { question: inputValue, model_id: selectedLLMModel };
      } else if (documentAgentMode) {
        endpoint = '/api/qa/document-agent';
        payload = { 
          question: inputValue,
          filename: selectedDocument || null,
          model_id: selectedLLMModel
        };
      } else if (hybridMode) {
        endpoint = '/api/qa/hybrid';
        payload = { 
          question: inputValue,
          filename: selectedDocument || null,
          model_id: selectedLLMModel
        };
      } else if (multiAgentMode) {
        endpoint = '/api/qa/multi-agent';
        payload = { question: inputValue, model_id: selectedLLMModel };
      }

      const response = await axios.post(endpoint, payload);
      
      if (response.data.success) {
        const assistantMessage = {
          type: 'assistant',
          content: response.data.answer,
          timestamp: new Date().toISOString(),
          context: response.data.context,
          processing_info: response.data.processing_info,
          agent_analysis: response.data.agent_analysis,
          source_chunks: response.data.source_chunks
        };
        addMessage(assistantMessage);
      } else {
        throw new Error(response.data.error || '응답 처리 중 오류가 발생했습니다.');
      }
    } catch (error) {
      console.error('Error sending message:', error);
      const errorMessage = {
        type: 'assistant',
        content: `죄송합니다. 오류가 발생했습니다: ${error.response?.data?.detail || error.message}`,
        timestamp: new Date().toISOString(),
        isError: true
      };
      addMessage(errorMessage);
    } finally {
      setIsLoading(false);
    }
  };

  const getDocumentTypeIcon = (type) => {
    const iconMap = {
      legal: <BookOutlined style={{ color: '#722ed1' }} />,
      technical: <BarChartOutlined style={{ color: '#1890ff' }} />,
      business: <TeamOutlined style={{ color: '#52c41a' }} />,
      rfp: <FileTextOutlined style={{ color: '#fa8c16' }} />,
      manual: <FileTextOutlined style={{ color: '#eb2f96' }} />,
      specification: <FileTextOutlined style={{ color: '#13c2c2' }} />,
      report: <FileTextOutlined style={{ color: '#f5222d' }} />,
      general: <FileTextOutlined style={{ color: '#8c8c8c' }} />
    };
    return iconMap[type] || <FileTextOutlined style={{ color: '#8c8c8c' }} />;
  };

  const getDocumentTypeName = (type) => {
    const nameMap = {
      legal: '법률',
      technical: '기술',
      business: '비즈니스',
      rfp: 'RFP',
      manual: '매뉴얼',
      specification: '사양서',
      report: '보고서',
      general: '일반'
    };
    return nameMap[type] || '일반';
  };

  const renderProcessingInfo = (processingInfo) => {
    if (!processingInfo) return null;

    return (
      <Collapse size="small" style={{ marginTop: '12px' }}>
        <Panel header="처리 정보" key="processing">
          <div style={{ fontSize: '12px' }}>
            <p><strong>처리 시간:</strong> {processingInfo.processing_time}초</p>
            <p><strong>검색된 문서:</strong> {processingInfo.documents_searched}개</p>
            <p><strong>사용된 청크:</strong> {processingInfo.chunks_used}개</p>
            {processingInfo.agent_used && (
              <p><strong>사용된 에이전트:</strong> {processingInfo.agent_used}</p>
            )}
          </div>
        </Panel>
      </Collapse>
    );
  };

  const renderAgentAnalysis = (agentAnalysis) => {
    if (!agentAnalysis) return null;

    return (
      <Collapse size="small" style={{ marginTop: '12px' }}>
        <Panel header="에이전트 분석" key="agent">
          <div style={{ fontSize: '12px' }}>
            {Object.entries(agentAnalysis).map(([agent, analysis]) => (
              <div key={agent} style={{ marginBottom: '12px' }}>
                <Text strong>{agent} 에이전트:</Text>
                <div style={{ marginLeft: '16px' }}>
                  <p><strong>신뢰도:</strong> {analysis.confidence}</p>
                  <p><strong>관련성:</strong> {analysis.relevance}</p>
                  <p><strong>답변 품질:</strong> {analysis.quality}</p>
                </div>
              </div>
            ))}
          </div>
        </Panel>
      </Collapse>
    );
  };

  const renderSourceChunks = (sourceChunks) => {
    if (!sourceChunks || sourceChunks.length === 0) return null;

    // 5개로 제한
    const limitedChunks = sourceChunks.slice(0, 5);

    return (
      <Collapse size="small" style={{ marginTop: '12px' }}>
        <Panel header={`참조 문서 (${limitedChunks.length}개)`} key="sources">
          <div style={{ maxHeight: '200px', overflowY: 'auto' }}>
            {limitedChunks.map((chunk, index) => {
              // 조문번호 검색 결과인지 확인
              const isArticleSearch = chunk.search_type === 'article_metadata' || chunk.search_type === 'article_content';
              const isRequirementSearch = chunk.search_type === 'requirement_id';
              const isKeywordSearch = chunk.search_type === 'keyword';
              
              // 검색 타입에 따른 배경색 설정
              let backgroundColor = '#f9f9f9';
              let borderColor = '#f0f0f0';
              let tagColor = 'default';
              
              if (isArticleSearch) {
                backgroundColor = '#f6ffed';
                borderColor = '#b7eb8f';
                tagColor = 'success';
              } else if (isRequirementSearch) {
                backgroundColor = '#e6f7ff';
                borderColor = '#91d5ff';
                tagColor = 'processing';
              } else if (isKeywordSearch) {
                backgroundColor = '#fff7e6';
                borderColor = '#ffd591';
                tagColor = 'warning';
              }
              
              return (
                <div key={index} style={{ 
                  padding: '8px', 
                  border: `1px solid ${borderColor}`, 
                  borderRadius: '4px', 
                  marginBottom: '8px',
                  fontSize: '12px',
                  backgroundColor: backgroundColor
                }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '4px' }}>
                    <Text strong>출처:</Text> {chunk.source}
                    <Tag color={tagColor} size="small">
                      {chunk.search_description || chunk.search_type}
                    </Tag>
                  </div>
                  {chunk.article_number && (
                    <div style={{ marginBottom: '4px' }}>
                      <Text strong>조문번호:</Text> {chunk.article_number}
                      {chunk.match_source && (
                        <Text type="secondary" style={{ marginLeft: '8px' }}>
                          ({chunk.match_source === 'metadata' ? '메타데이터' : '내용'} 매칭)
                        </Text>
                      )}
                    </div>
                  )}
                  {chunk.requirement_id && (
                    <div style={{ marginBottom: '4px' }}>
                      <Text strong>요구사항 ID:</Text> {chunk.requirement_id}
                    </div>
                  )}
                  <div style={{ marginBottom: '4px' }}>
                    <Text strong>유사도:</Text> {(chunk.score * 100).toFixed(1)}%
                  </div>
                  <Text type="secondary">{chunk.content.substring(0, 200)}...</Text>
                </div>
              );
            })}
          </div>
        </Panel>
      </Collapse>
    );
  };

  const renderMessage = (message, index) => {
    const isUser = message.type === 'user';
    
    return (
      <div key={index} style={{ 
        marginBottom: '16px',
        display: 'flex',
        flexDirection: isUser ? 'row-reverse' : 'row',
        alignItems: 'flex-start'
      }}>
        <Avatar 
          icon={isUser ? <UserOutlined /> : <RobotOutlined />}
          style={{ 
            backgroundColor: isUser ? '#1890ff' : '#52c41a',
            margin: isUser ? '0 0 0 8px' : '0 8px 0 0'
          }}
        />
        <div style={{ 
          maxWidth: '70%',
          backgroundColor: isUser ? '#e6f7ff' : message.isError ? '#fff2f0' : '#f6ffed',
          padding: '12px',
          borderRadius: '8px',
          border: `1px solid ${isUser ? '#91d5ff' : message.isError ? '#ffccc7' : '#b7eb8f'}`
        }}>
          <div style={{ fontSize: '14px', lineHeight: '1.6', textAlign: 'left' }}>
            {isUser ? (
              message.content
            ) : (
              <div style={{ textAlign: 'left' }}>
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    code({node, inline, className, children, ...props}) {
                      const match = /language-(\w+)/.exec(className || '');
                      return !inline && match ? (
                        <SyntaxHighlighter
                          style={vscDarkPlus}
                          language={match[1]}
                          PreTag="div"
                          {...props}
                        >
                          {String(children).replace(/\n$/, '')}
                        </SyntaxHighlighter>
                      ) : (
                        <code className={className} {...props}>
                          {children}
                        </code>
                      );
                    },
                    img({src, alt, ...props}) {
                      return (
                        <img
                          src={src}
                          alt={alt}
                          style={{ maxWidth: '100%', cursor: 'pointer' }}
                          onClick={() => setImageModal({ visible: true, src, alt })}
                          {...props}
                        />
                      );
                    }
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>
            )}
          </div>
          
          <div style={{ 
            fontSize: '12px', 
            color: '#8c8c8c', 
            marginTop: '8px',
            textAlign: isUser ? 'right' : 'left'
          }}>
            {new Date(message.timestamp).toLocaleTimeString()}
          </div>

          {!isUser && message.processing_info && renderProcessingInfo(message.processing_info)}
          {!isUser && message.agent_analysis && renderAgentAnalysis(message.agent_analysis)}
          {!isUser && message.source_chunks && renderSourceChunks(message.source_chunks)}
        </div>
      </div>
    );
  };

  return (
    <div style={{ padding: '20px' }}>
      <Space direction="vertical" style={{ width: '100%' }} size="large">
        {/* 헤더 */}
        <Card>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <Title level={3} style={{ margin: 0, display: 'flex', alignItems: 'center' }}>
                <RobotOutlined style={{ marginRight: 8, color: '#52c41a' }} />
                질의응답 시스템
              </Title>
              <Text type="secondary">AI 기반 문서 질의응답 서비스</Text>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <Button 
                onClick={clearMessages} 
                size={isMobile ? 'small' : 'middle'}
                style={{ marginRight: isMobile ? '0' : '8px' }}
              >
                대화 지우기
              </Button>
              <Text type="secondary" style={{ fontSize: isMobile ? '11px' : '14px' }}>
                {documentAgentStatus.total_agents ? `${documentAgentStatus.total_agents}개 문서 에이전트` : '에이전트 초기화 중'}
              </Text>
            </div>
          </div>
        </Card>

        {/* 대화 내용 */}
        <Card title="대화 내용">
          <div style={{ 
            display: 'flex',
            flexDirection: 'column',
            height: '600px'
          }}>
            {/* 메시지 영역 */}
            <div style={{ 
              flex: 1,
              overflowY: 'auto',
              padding: '10px',
              marginBottom: '16px'
            }}>
              {messages.length === 0 ? (
                <div style={{ 
                  textAlign: 'center', 
                  color: '#8c8c8c',
                  marginTop: '50px'
                }}>
                  <RobotOutlined style={{ fontSize: '48px', marginBottom: '16px' }} />
                  <Title level={4} type="secondary">질문을 입력해주세요</Title>
                  <Text type="secondary">
                    기본 모드, 멀티 에이전트 모드, 문서별 에이전트 모드 중 선택하여 질문하세요
                  </Text>
                </div>
              ) : (
                messages.map((message, index) => renderMessage(message, index))
              )}
              
              {isLoading && (
                <div style={{ 
                  display: 'flex', 
                  justifyContent: 'center', 
                  padding: '20px' 
                }}>
                  <Spin size="large" />
                </div>
              )}
              
              <div ref={messagesEndRef} />
            </div>

            {/* 입력 영역 - 하단 고정 */}
            <div style={{
              borderTop: '1px solid #f0f0f0',
              paddingTop: '16px'
            }}>
          {/* 모드 선택 */}
          <div style={{ 
            marginBottom: '12px',
            padding: isMobile ? '12px' : '8px 12px',
            background: '#f8f9fa',
            borderRadius: '6px'
          }}>

            {isMobile ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <Space>
                    <TeamOutlined style={{ color: '#1890ff' }} />
                    <Text strong style={{ fontSize: '14px' }}>멀티 에이전트</Text>
                  </Space>
                  <Switch
                    checked={multiAgentMode}
                    onChange={(checked) => {
                      setMultiAgentMode(checked);
                      if (checked) {
                        setDocumentAgentMode(false);
                        setHybridMode(false);
                        setTypeAgentMode(false);
                      }
                    }}
                    size="small"
                    checkedChildren="ON"
                    unCheckedChildren="OFF"
                  />
                </div>
                
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <Space>
                    <FileTextOutlined style={{ color: '#52c41a' }} />
                    <Text strong style={{ fontSize: '14px' }}>문서별 에이전트</Text>
                  </Space>
                  <Switch
                    checked={documentAgentMode}
                    onChange={(checked) => {
                      setDocumentAgentMode(checked);
                      if (checked) {
                        setMultiAgentMode(false);
                        setHybridMode(false);
                        setTypeAgentMode(false);
                      }
                    }}
                    size="small"
                    checkedChildren="ON"
                    unCheckedChildren="OFF"
                  />
                </div>
                
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <Space>
                    <BulbOutlined style={{ color: '#f5222d' }} />
                    <Text strong style={{ fontSize: '14px' }}>하이브리드</Text>
                  </Space>
                  <Switch
                    checked={hybridMode}
                    onChange={(checked) => {
                      setHybridMode(checked);
                      if (checked) {
                        setMultiAgentMode(false);
                        setDocumentAgentMode(false);
                        setTypeAgentMode(false);
                      }
                    }}
                    size="small"
                    checkedChildren="ON"
                    unCheckedChildren="OFF"
                  />
                </div>
                
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <Space>
                    <BookOutlined style={{ color: '#13c2c2' }} />
                    <Text strong style={{ fontSize: '14px' }}>유형별 에이전트</Text>
                  </Space>
                  <Switch
                    checked={typeAgentMode}
                    onChange={(checked) => {
                      setTypeAgentMode(checked);
                      if (checked) {
                        setMultiAgentMode(false);
                        setDocumentAgentMode(false);
                        setHybridMode(false);
                      }
                    }}
                    size="small"
                    checkedChildren="ON"
                    unCheckedChildren="OFF"
                  />
                </div>
                
                <Text type="secondary" style={{ fontSize: '11px', textAlign: 'center' }}>
                  {hybridMode ? '문서별 + 멀티 에이전트 검증' :
                   typeAgentMode ? '문서 유형별 전문 에이전트' :
                   documentAgentMode ? '문서별 전문 분석' : 
                   multiAgentMode ? '고급 분석 활성화' : '기본 모드'}
                </Text>
                
                {/* LLM 모델 선택 */}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '8px' }}>
                  <Space>
                    <RobotOutlined style={{ color: '#722ed1' }} />
                    <Text strong style={{ fontSize: '14px' }}>LLM 모델</Text>
                  </Space>
                  <Select
                    value={selectedLLMModel}
                    onChange={setSelectedLLMModel}
                    size="small"
                    style={{ width: '120px' }}
                  >
                    {availableLLMModels.map(model => (
                      <Option key={model.id} value={model.id}>
                        {model.name}
                      </Option>
                    ))}
                  </Select>
                </div>
              </div>
            ) : (
              <div>
                <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: '8px', marginBottom: '8px' }}>
                  <Space>
                    <TeamOutlined style={{ color: '#1890ff' }} />
                    <Text strong>멀티 에이전트 모드</Text>
                    <Switch
                      checked={multiAgentMode}
                      onChange={(checked) => {
                        setMultiAgentMode(checked);
                        if (checked) {
                          setDocumentAgentMode(false);
                          setHybridMode(false);
                          setTypeAgentMode(false);
                        }
                      }}
                      size="small"
                      checkedChildren="ON"
                      unCheckedChildren="OFF"
                    />
                  </Space>
                  
                  <Divider type="vertical" />
                  
                  <Space>
                    <FileTextOutlined style={{ color: '#52c41a' }} />
                    <Text strong>문서별 에이전트 모드</Text>
                    <Switch
                      checked={documentAgentMode}
                      onChange={(checked) => {
                        setDocumentAgentMode(checked);
                        if (checked) {
                          setMultiAgentMode(false);
                          setHybridMode(false);
                          setTypeAgentMode(false);
                        }
                      }}
                      size="small"
                      checkedChildren="ON"
                      unCheckedChildren="OFF"
                    />
                  </Space>
                  
                  <Divider type="vertical" />
                  
                  <Space>
                    <BulbOutlined style={{ color: '#f5222d' }} />
                    <Text strong>하이브리드 모드</Text>
                    <Switch
                      checked={hybridMode}
                      onChange={(checked) => {
                        setHybridMode(checked);
                        if (checked) {
                          setMultiAgentMode(false);
                          setDocumentAgentMode(false);
                          setTypeAgentMode(false);
                        }
                      }}
                      size="small"
                      checkedChildren="ON"
                      unCheckedChildren="OFF"
                    />
                  </Space>
                  
                  <Divider type="vertical" />
                  
                  <Space>
                    <BookOutlined style={{ color: '#13c2c2' }} />
                    <Text strong>유형별 에이전트</Text>
                    <Switch
                      checked={typeAgentMode}
                      onChange={(checked) => {
                        setTypeAgentMode(checked);
                        if (checked) {
                          setMultiAgentMode(false);
                          setDocumentAgentMode(false);
                          setHybridMode(false);
                        }
                      }}
                      size="small"
                      checkedChildren="ON"
                      unCheckedChildren="OFF"
                    />
                  </Space>
                </div>
                
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '8px' }}>
                  <Text type="secondary" style={{ fontSize: '12px' }}>
                    {hybridMode ? '문서별 전문 분석 + 멀티 에이전트 검증' :
                     typeAgentMode ? '문서 유형별 전문 에이전트' :
                     documentAgentMode ? '문서별 전문 분석' : 
                     multiAgentMode ? '고급 분석 활성화' : '기본 모드'}
                  </Text>
                  
                  {/* LLM 모델 선택 */}
                  <Space>
                    <RobotOutlined style={{ color: '#722ed1' }} />
                    <Text strong style={{ fontSize: '12px' }}>LLM 모델:</Text>
                    <Select
                      value={selectedLLMModel}
                      onChange={setSelectedLLMModel}
                      size="small"
                      style={{ width: '200px' }}
                      placeholder="모델 선택"
                      optionLabelProp="label"
                    >
                      {availableLLMModels.map(model => (
                        <Option 
                          key={model.id} 
                          value={model.id}
                          disabled={model.available === false}
                          label={model.name}
                        >
                          <div style={{ padding: '2px 0' }}>
                            <div style={{ 
                              fontWeight: 'bold', 
                              fontSize: '12px',
                              color: model.available === false ? '#999' : 'inherit',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap'
                            }}>
                              {model.name}
                              {model.available === false && <Tag color="red" size="small" style={{ marginLeft: 4 }}>사용불가</Tag>}
                            </div>
                            <div style={{ 
                              fontSize: '10px', 
                              color: model.available === false ? '#ccc' : '#666',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap'
                            }}>
                              {model.description}
                            </div>
                          </div>
                        </Option>
                      ))}
                    </Select>
                  </Space>
                </div>
              </div>
            )}
          </div>
          
          {/* 문서 선택 */}
          {(documentAgentMode || hybridMode) && (
            <div style={{ marginBottom: '12px', textAlign: 'left' }}>
              <Text strong style={{ marginBottom: '8px', display: 'block', textAlign: 'left' }}>
                문서 선택 (선택하지 않으면 자동 선택):
              </Text>
              <Select
                style={{ width: '100%', textAlign: 'left' }}
                placeholder="문서를 선택하세요 (전체 검색은 비워두세요)"
                allowClear
                value={selectedDocument}
                onChange={setSelectedDocument}
                showSearch
                filterOption={(input, option) =>
                  option.children.toLowerCase().indexOf(input.toLowerCase()) >= 0
                }
              >
                {Array.isArray(availableDocuments) ? availableDocuments.map(doc => (
                  <Option key={doc.filename} value={doc.filename}>
                    <div style={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', textAlign: 'left' }}>
                      {documentAgentStatus.agents && documentAgentStatus.agents[doc.filename] ? (
                        <>
                          {getDocumentTypeIcon(documentAgentStatus.agents[doc.filename].document_type)}
                          <span style={{ marginLeft: '8px', wordBreak: 'break-word', textAlign: 'left' }}>
                            {isMobile ? doc.filename.slice(0, 30) + (doc.filename.length > 30 ? '...' : '') : doc.filename}
                          </span>
                          <span style={{ marginLeft: '4px', color: '#666', fontSize: '12px', textAlign: 'left' }}>
                            ({getDocumentTypeName(documentAgentStatus.agents[doc.filename].document_type)})
                          </span>
                        </>
                      ) : (
                        <>
                          <FileTextOutlined style={{ color: '#8c8c8c' }} />
                          <span style={{ marginLeft: '8px', wordBreak: 'break-word', textAlign: 'left' }}>
                            {isMobile ? doc.filename.slice(0, 30) + (doc.filename.length > 30 ? '...' : '') : doc.filename}
                          </span>
                        </>
                      )}
                    </div>
                  </Option>
                )) : null}
              </Select>
            </div>
          )}
          
          {/* 문서 유형 선택 */}
          {typeAgentMode && (
            <div style={{ marginBottom: '12px', textAlign: 'left' }}>
              <Text strong style={{ marginBottom: '8px', display: 'block', textAlign: 'left' }}>
                문서 유형 선택 (선택하지 않으면 자동 선택):
              </Text>
              <Select
                style={{ width: '100%', textAlign: 'left' }}
                placeholder="문서 유형을 선택하세요 (전체 검색은 비워두세요)"
                allowClear
                value={selectedDocumentType}
                onChange={setSelectedDocumentType}
              >
                {Array.isArray(documentTypes) ? documentTypes.map(type => {
                  // documentAgentStatus에서 해당 유형의 파일 개수 가져오기
                  const fileCount = documentAgentStatus?.type_agents?.[type.value]?.file_count || 0;
                  
                  return (
                    <Option key={type.value} value={type.value}>
                      <div style={{ display: 'flex', alignItems: 'center', textAlign: 'left' }}>
                        {getDocumentTypeIcon(type.value)}
                        <span style={{ marginLeft: '8px' }}>
                          {getDocumentTypeName(type.value)} ({fileCount}개 파일)
                        </span>
                      </div>
                    </Option>
                  );
                }) : null}
              </Select>
            </div>
          )}
          
          {/* 입력 필드 */}
          {isMobile ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              <TextArea
                placeholder={
                  typeAgentMode ? 
                    `유형별 에이전트 모드: 질문을 입력하세요... (${selectedDocumentType ? `${selectedDocumentType} 유형 전용` : '자동 유형 선택'})` :
                  documentAgentMode ? 
                    `문서별 에이전트 모드: 질문을 입력하세요... (${selectedDocument ? `${selectedDocument} 문서 전용` : '자동 문서 선택'})` :
                  multiAgentMode ? 
                    "멀티 에이전트 모드: 질문을 입력하세요... (고급 분석 및 검증)" : 
                    "질문을 입력하세요... (Shift+Enter로 줄바꿈)"
                }
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyPress={handleKeyPress}
                disabled={isLoading}
                autoSize={{ minRows: 2, maxRows: 4 }}
                style={{ resize: 'none' }}
              />
              <Button
                type="primary"
                icon={typeAgentMode ? <BookOutlined /> :
                      documentAgentMode ? <FileTextOutlined /> : 
                      multiAgentMode ? <TeamOutlined /> : <SendOutlined />}
                onClick={handleSendMessage}
                disabled={isLoading || !inputValue.trim()}
                block
              >
                {typeAgentMode ? '유형 분석' : documentAgentMode ? '문서 분석' : multiAgentMode ? '고급 분석' : '전송'}
              </Button>
            </div>
          ) : (
            <Space.Compact style={{ width: '100%' }}>
              <TextArea
                placeholder={
                  typeAgentMode ? 
                    `유형별 에이전트 모드: 질문을 입력하세요... (${selectedDocumentType ? `${selectedDocumentType} 유형 전용` : '자동 유형 선택'})` :
                  documentAgentMode ? 
                    `문서별 에이전트 모드: 질문을 입력하세요... (${selectedDocument ? `${selectedDocument} 문서 전용` : '자동 문서 선택'})` :
                  multiAgentMode ? 
                    "멀티 에이전트 모드: 질문을 입력하세요... (고급 분석 및 검증)" : 
                    "질문을 입력하세요... (Shift+Enter로 줄바꿈)"
                }
                value={inputValue}
                onChange={(e) => setInputValue(e.target.value)}
                onKeyPress={handleKeyPress}
                disabled={isLoading}
                autoSize={{ minRows: 1, maxRows: 4 }}
                style={{ resize: 'none' }}
              />
              <Button
                type="primary"
                icon={typeAgentMode ? <BookOutlined /> :
                      documentAgentMode ? <FileTextOutlined /> : 
                      multiAgentMode ? <TeamOutlined /> : <SendOutlined />}
                onClick={handleSendMessage}
                disabled={isLoading || !inputValue.trim()}
                style={{ height: 'auto' }}
              >
                {typeAgentMode ? '유형 분석' : documentAgentMode ? '문서 분석' : multiAgentMode ? '고급 분석' : '전송'}
              </Button>
            </Space.Compact>
          )}
            </div>
          </div>
        </Card>
      </Space>

      {/* 이미지 모달 */}
      <Modal
        title={imageModal.alt}
        open={imageModal.visible}
        onCancel={() => setImageModal({ visible: false, src: '', alt: '' })}
        footer={null}
        width={800}
      >
        <img
          src={imageModal.src}
          alt={imageModal.alt}
          style={{ width: '100%', height: 'auto' }}
        />
      </Modal>
    </div>
  );
};

export default QAPage;