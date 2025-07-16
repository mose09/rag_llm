import React, { useState, useEffect, useRef } from 'react';
import { Input, Button, Card, Avatar, Typography, Space, Modal, message, Spin, Switch, Progress, Collapse, Tag, Statistic, Row, Col } from 'antd';
import { SendOutlined, UserOutlined, RobotOutlined, TeamOutlined, CheckCircleOutlined, ClockCircleOutlined, BarChartOutlined, BulbOutlined } from '@ant-design/icons';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';
import { useChat } from '../context/ChatContext';

const { TextArea } = Input;
const { Text, Title } = Typography;
const { Panel } = Collapse;

const QAPage = () => {
  const { messages, isLoading, setIsLoading, addMessage, clearMessages } = useChat();
  const [inputValue, setInputValue] = useState('');
  const [imageModal, setImageModal] = useState({ visible: false, src: '', alt: '' });
  const [multiAgentMode, setMultiAgentMode] = useState(false);
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSendMessage = async () => {
    if (!inputValue.trim()) return;

    const userMessage = {
      id: Date.now(),
      type: 'user',
      content: inputValue,
      timestamp: new Date().toLocaleTimeString()
    };

    addMessage(userMessage);
    setInputValue('');
    setIsLoading(true);

    try {
      const endpoint = multiAgentMode ? '/api/qa/multi-agent' : '/api/qa';
      const response = await axios.post(endpoint, {
        question: inputValue
      });

      const aiMessage = {
        id: Date.now() + 1,
        type: 'ai',
        content: response.data.answer,
        multiAgentMode: multiAgentMode,
        multiAgentInfo: response.data.multi_agent_info || null,
        sourceDocuments: response.data.source_documents || [],
        chunkIds: response.data.chunk_ids || [],
        timestamp: new Date().toLocaleTimeString()
      };

      addMessage(aiMessage);
    } catch (error) {
      message.error('질의응답 처리 중 오류가 발생했습니다.');
      const errorMessage = {
        id: Date.now() + 1,
        type: 'ai',
        content: '죄송합니다. 현재 서비스에 문제가 있습니다. 나중에 다시 시도해주세요.',
        timestamp: new Date().toLocaleTimeString()
      };
      addMessage(errorMessage);
    } finally {
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleImageClick = (src, alt) => {
    setImageModal({ visible: true, src, alt });
  };

  const clearHistory = () => {
    clearMessages();
    message.success('대화 히스토리가 삭제되었습니다.');
  };

  const renderMessage = (message) => {
    const isUser = message.type === 'user';
    
    return (
      <div
        key={message.id}
        className={`chat-message ${isUser ? 'user' : 'ai'}`}
      >
        <Avatar
          className={`message-avatar ${isUser ? 'user' : 'ai'}`}
          icon={isUser ? <UserOutlined /> : <RobotOutlined />}
        />
        <div className={`message-content ${isUser ? 'user' : 'ai'}`}>
          <div style={{ marginBottom: '8px' }}>
            {isUser ? (
              message.content
            ) : (
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  code({ node, inline, className, children, ...props }) {
                    const match = /language-(\w+)/.exec(className || '');
                    return !inline && match ? (
                      <SyntaxHighlighter
                        {...props}
                        children={String(children).replace(/\n$/, '')}
                        style={vscDarkPlus}
                        language={match[1]}
                        PreTag="div"
                      />
                    ) : (
                      <code {...props} className={className}>
                        {children}
                      </code>
                    );
                  },
                  table: ({ node, ...props }) => (
                    <table style={{ 
                      borderCollapse: 'collapse',
                      width: '100%',
                      margin: '16px 0'
                    }} {...props} />
                  ),
                  th: ({ node, ...props }) => (
                    <th style={{ 
                      border: '1px solid #ddd',
                      padding: '8px',
                      backgroundColor: '#f5f5f5',
                      textAlign: 'left'
                    }} {...props} />
                  ),
                  td: ({ node, ...props }) => (
                    <td style={{ 
                      border: '1px solid #ddd',
                      padding: '8px'
                    }} {...props} />
                  ),
                  blockquote: ({ node, ...props }) => (
                    <blockquote style={{ 
                      borderLeft: '4px solid #1890ff',
                      paddingLeft: '16px',
                      margin: '16px 0',
                      color: '#666',
                      backgroundColor: '#f9f9f9',
                      padding: '16px'
                    }} {...props} />
                  ),
                  ul: ({ node, ...props }) => (
                    <ul style={{ 
                      paddingLeft: '20px',
                      margin: '12px 0'
                    }} {...props} />
                  ),
                  ol: ({ node, ...props }) => (
                    <ol style={{ 
                      paddingLeft: '20px',
                      margin: '12px 0'
                    }} {...props} />
                  ),
                  li: ({ node, ...props }) => (
                    <li style={{ 
                      marginBottom: '4px',
                      lineHeight: '1.6'
                    }} {...props} />
                  ),
                  h1: ({ node, ...props }) => (
                    <h1 style={{ 
                      color: '#1890ff',
                      borderBottom: '2px solid #1890ff',
                      paddingBottom: '8px',
                      margin: '24px 0 16px 0'
                    }} {...props} />
                  ),
                  h2: ({ node, ...props }) => (
                    <h2 style={{ 
                      color: '#1890ff',
                      borderBottom: '1px solid #e6f7ff',
                      paddingBottom: '6px',
                      margin: '20px 0 12px 0'
                    }} {...props} />
                  ),
                  h3: ({ node, ...props }) => (
                    <h3 style={{ 
                      color: '#1890ff',
                      margin: '16px 0 8px 0'
                    }} {...props} />
                  ),
                  p: ({ node, ...props }) => (
                    <p style={{ 
                      margin: '8px 0',
                      lineHeight: '1.6'
                    }} {...props} />
                  ),
                  strong: ({ node, ...props }) => (
                    <strong style={{ 
                      color: '#1890ff',
                      fontWeight: 'bold'
                    }} {...props} />
                  )
                }}
              >
                {message.content}
              </ReactMarkdown>
            )}
          </div>
          
          {/* 이미지 청크 렌더링 */}
          {!isUser && message.sourceDocuments && message.sourceDocuments.map((doc, index) => (
            doc.base64_data && (
              <div key={index} style={{ marginTop: '8px' }}>
                <img
                  src={doc.base64_data}
                  alt={`이미지 청크 ${index + 1}`}
                  className="image-preview"
                  onClick={() => handleImageClick(doc.base64_data, `이미지 청크 ${index + 1}`)}
                />
              </div>
            )
          ))}
          
          {/* 소스 문서 정보 */}
          {!isUser && message.sourceDocuments && message.sourceDocuments.length > 0 && (
            <div className="source-documents">
              <Text type="secondary" style={{ fontSize: '12px' }}>
                참조 문서:
              </Text>
              {message.sourceDocuments.map((doc, index) => (
                <div key={index} className="source-document">
                  <Text type="secondary">
                    {doc.filename} ({doc.search_type})
                  </Text>
                </div>
              ))}
            </div>
          )}
          
          {/* 멀티 에이전트 정보 */}
          {!isUser && message.multiAgentMode && message.multiAgentInfo && (
            <div style={{ marginTop: '16px' }}>
              <Collapse size="small" ghost>
                <Panel 
                  header={
                    <div style={{ display: 'flex', alignItems: 'center' }}>
                      <TeamOutlined style={{ marginRight: '8px', color: '#1890ff' }} />
                      <Text strong>멀티 에이전트 분석 결과</Text>
                      <Tag color={message.multiAgentInfo.confidence_score >= 0.8 ? 'green' : 
                                 message.multiAgentInfo.confidence_score >= 0.6 ? 'orange' : 'red'} 
                           style={{ marginLeft: '8px' }}>
                        신뢰도: {(message.multiAgentInfo.confidence_score * 100).toFixed(1)}%
                      </Tag>
                    </div>
                  } 
                  key="multi-agent-info"
                >
                  <Row gutter={[16, 16]}>
                    <Col span={8}>
                      <Card size="small">
                        <Statistic
                          title="처리 시간"
                          value={message.multiAgentInfo.processing_time}
                          precision={2}
                          suffix="초"
                          prefix={<ClockCircleOutlined />}
                        />
                      </Card>
                    </Col>
                    <Col span={8}>
                      <Card size="small">
                        <Statistic
                          title="신뢰도"
                          value={message.multiAgentInfo.confidence_score * 100}
                          precision={1}
                          suffix="%"
                          prefix={<BarChartOutlined />}
                        />
                      </Card>
                    </Col>
                    <Col span={8}>
                      <Card size="small">
                        <Statistic
                          title="활성 에이전트"
                          value={Object.keys(message.multiAgentInfo.agent_results || {}).length}
                          prefix={<TeamOutlined />}
                        />
                      </Card>
                    </Col>
                  </Row>
                  
                  {/* 에이전트 처리 단계 */}
                  {message.multiAgentInfo.agent_results && (
                    <div style={{ marginTop: '16px' }}>
                      <Text strong>에이전트 처리 단계:</Text>
                      <div style={{ marginTop: '8px' }}>
                        {Object.entries(message.multiAgentInfo.agent_results).map(([agentName, result]) => (
                          <div key={agentName} style={{ marginBottom: '8px' }}>
                            <Tag 
                              color="blue" 
                              icon={<CheckCircleOutlined />}
                              style={{ marginRight: '8px' }}
                            >
                              {agentName === 'document_analysis' ? '📄 문서 분석' :
                               agentName === 'search' ? '🔍 검색' :
                               agentName === 'reasoning' ? '🧠 추론' :
                               agentName === 'answer_generation' ? '✍️ 답변 생성' :
                               agentName === 'validation' ? '🔍 검증' :
                               agentName === 'coordinator' ? '🎯 조정' : agentName}
                            </Tag>
                            {result.error ? (
                              <Text type="danger">오류: {result.error}</Text>
                            ) : (
                              <Text type="secondary">완료</Text>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  
                  {/* 검증 결과 */}
                  {message.multiAgentInfo.validation_results && (
                    <div style={{ marginTop: '16px' }}>
                      <Text strong>검증 결과:</Text>
                      <div style={{ marginTop: '8px' }}>
                        {Object.entries(message.multiAgentInfo.validation_results).map(([key, value]) => (
                          key !== 'error' && key !== 'overall_score' && (
                            <div key={key} style={{ marginBottom: '8px' }}>
                              <Text style={{ marginRight: '8px' }}>
                                {key === 'fact_check' ? '사실 확인' :
                                 key === 'completeness_check' ? '완성도' :
                                 key === 'consistency_check' ? '일관성' :
                                 key === 'relevance_check' ? '관련성' : key}:
                              </Text>
                              <Progress 
                                percent={value * 100} 
                                size="small" 
                                style={{ width: '100px', display: 'inline-block' }}
                                strokeColor={value >= 0.8 ? '#52c41a' : 
                                           value >= 0.6 ? '#faad14' : '#f5222d'}
                              />
                              <Text style={{ marginLeft: '8px' }}>
                                {(value * 100).toFixed(1)}%
                              </Text>
                            </div>
                          )
                        ))}
                      </div>
                    </div>
                  )}
                  
                  {/* 개선 제안 */}
                  {message.multiAgentInfo.improvement_suggestions && message.multiAgentInfo.improvement_suggestions.length > 0 && (
                    <div style={{ marginTop: '16px' }}>
                      <Text strong>
                        <BulbOutlined style={{ marginRight: '8px' }} />
                        개선 제안:
                      </Text>
                      <ul style={{ marginTop: '8px', paddingLeft: '16px' }}>
                        {message.multiAgentInfo.improvement_suggestions.map((suggestion, index) => (
                          <li key={index} style={{ marginBottom: '4px' }}>
                            <Text type="secondary">{suggestion}</Text>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </Panel>
              </Collapse>
            </div>
          )}
          
          <div style={{ marginTop: '8px', textAlign: 'right' }}>
            <Text type="secondary" style={{ fontSize: '10px' }}>
              {message.timestamp}
            </Text>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      {/* 헤더 */}
      <div style={{ 
        padding: '16px', 
        borderBottom: '1px solid #f0f0f0',
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'center'
      }}>
        <div>
          <Title level={4} style={{ margin: 0 }}>AI 질의응답</Title>
          <Text type="secondary">PDF 문서에 대해 질문해보세요</Text>
        </div>
        <Button onClick={clearHistory} type="text" danger>
          대화 히스토리 삭제
        </Button>
      </div>

      {/* 메시지 영역 */}
      <div 
        className="chat-messages"
        style={{
          flex: 1,
          overflowY: 'auto',
          padding: '20px',
          background: '#f5f5f5'
        }}
      >
        {messages.length === 0 ? (
          <div style={{ 
            textAlign: 'center', 
            padding: '50px', 
            color: '#999' 
          }}>
            <RobotOutlined style={{ fontSize: '48px', marginBottom: '16px' }} />
            <div>PDF 문서에 대해 질문해주세요.</div>
            <div style={{ fontSize: '12px', marginTop: '8px' }}>
              예: "SFR-051에 대해 설명해줘", "시스템 아키텍처가 어떻게 되어있나요?"
            </div>
          </div>
        ) : (
          messages.map(renderMessage)
        )}
        
        {isLoading && (
          <div className="chat-message ai">
            <Avatar className="message-avatar ai" icon={<RobotOutlined />} />
            <div className="message-content ai">
              <Spin size="small" /> 답변을 생성하고 있습니다...
            </div>
          </div>
        )}
        
        <div ref={messagesEndRef} />
      </div>

      {/* 입력 영역 */}
      <div style={{ 
        padding: '16px', 
        borderTop: '1px solid #f0f0f0',
        background: '#fff'
      }}>
        {/* 멀티 에이전트 모드 토글 */}
        <div style={{ 
          display: 'flex', 
          justifyContent: 'space-between', 
          alignItems: 'center',
          marginBottom: '12px',
          padding: '8px 12px',
          background: '#f8f9fa',
          borderRadius: '6px'
        }}>
          <Space>
            <TeamOutlined style={{ color: '#1890ff' }} />
            <Text strong>멀티 에이전트 모드</Text>
            <Switch
              checked={multiAgentMode}
              onChange={setMultiAgentMode}
              size="small"
              checkedChildren="ON"
              unCheckedChildren="OFF"
            />
          </Space>
          <Text type="secondary" style={{ fontSize: '12px' }}>
            {multiAgentMode ? '고급 분석 활성화' : '기본 모드'}
          </Text>
        </div>
        
        <Space.Compact style={{ width: '100%' }}>
          <TextArea
            placeholder={multiAgentMode ? 
              "멀티 에이전트 모드: 질문을 입력하세요... (고급 분석 및 검증)" : 
              "질문을 입력하세요... (Shift+Enter로 줄바꿈)"}
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyPress={handleKeyPress}
            disabled={isLoading}
            autoSize={{ minRows: 1, maxRows: 4 }}
            style={{ resize: 'none' }}
          />
          <Button
            type="primary"
            icon={multiAgentMode ? <TeamOutlined /> : <SendOutlined />}
            onClick={handleSendMessage}
            disabled={isLoading || !inputValue.trim()}
            style={{ height: 'auto' }}
          >
            {multiAgentMode ? '분석' : '전송'}
          </Button>
        </Space.Compact>
      </div>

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