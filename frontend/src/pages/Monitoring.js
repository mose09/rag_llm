import React, { useState, useEffect } from 'react';
import { Card, Row, Col, Progress, Table, Tag, Alert, Spin, Typography, Space, Statistic, Tabs } from 'antd';
import { 
  CloudServerOutlined, 
  DatabaseOutlined, 
  FileTextOutlined, 
  CloudOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined,
  ExclamationCircleOutlined,
  ReloadOutlined,
  NodeIndexOutlined,
  ShareAltOutlined,
  TeamOutlined
} from '@ant-design/icons';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import axios from 'axios';

const { Title, Text, Paragraph } = Typography;
const { TabPane } = Tabs;

const Monitoring = () => {
  const [loading, setLoading] = useState(true);
  const [systemData, setSystemData] = useState(null);
  const [agentArchitecture, setAgentArchitecture] = useState(null);
  const [error, setError] = useState(null);
  const [lastUpdate, setLastUpdate] = useState(null);
  const [activeTab, setActiveTab] = useState('system');

  const fetchSystemData = async () => {
    try {
      setLoading(true);
      const response = await axios.get('/api/monitoring');
      setSystemData(response.data);
      setError(null);
      setLastUpdate(new Date().toLocaleString());
    } catch (err) {
      setError('시스템 데이터를 불러오는데 실패했습니다.');
      console.error('Monitoring fetch error:', err);
    } finally {
      setLoading(false);
    }
  };

  const fetchAgentArchitecture = async () => {
    try {
      const response = await axios.get('/api/agents/architecture');
      setAgentArchitecture(response.data);
    } catch (err) {
      console.error('Agent architecture fetch error:', err);
    }
  };

  useEffect(() => {
    fetchSystemData();
    fetchAgentArchitecture();
    
    // 30초마다 자동 갱신
    const interval = setInterval(() => {
      fetchSystemData();
      fetchAgentArchitecture();
    }, 30000);
    
    return () => clearInterval(interval);
  }, []);

  const getStatusColor = (status) => {
    switch (status) {
      case 'online': return 'success';
      case 'active': return 'success';
      case 'offline': return 'error';
      case 'warning': return 'warning';
      default: return 'default';
    }
  };

  if (loading) {
    return (
      <div style={{ padding: '20px', textAlign: 'center' }}>
        <Spin size="large" />
        <Title level={4} style={{ marginTop: '20px' }}>
          시스템 데이터 로딩 중...
        </Title>
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ padding: '20px' }}>
        <Alert
          message="오류 발생"
          description={error}
          type="error"
          showIcon
          action={
            <button
              onClick={() => window.location.reload()}
              style={{ 
                background: 'none', 
                border: 'none', 
                color: '#1890ff',
                cursor: 'pointer',
                textDecoration: 'underline'
              }}
            >
              새로고침
            </button>
          }
        />
      </div>
    );
  }

  // 에이전트 구성도 렌더링 함수
  const renderAgentArchitecture = () => {
    if (!agentArchitecture) {
      return <Spin size="large" />;
    }

    const { multi_agent_system, document_agent_system, system_integration } = agentArchitecture;

    return (
      <div style={{ padding: '20px' }}>
        <Space direction="vertical" style={{ width: '100%' }} size="large">
          {/* 시스템 개요 */}
          <Card title="에이전트 시스템 개요" extra={<TeamOutlined />}>
            <Row gutter={[16, 16]}>
              <Col span={8}>
                <Statistic
                  title="총 에이전트 수"
                  value={system_integration.total_agents}
                  suffix="개"
                  prefix={<NodeIndexOutlined />}
                />
              </Col>
              <Col span={8}>
                <Statistic
                  title="처리 모드"
                  value={system_integration.processing_modes.length}
                  suffix="개"
                  prefix={<ShareAltOutlined />}
                />
              </Col>
              <Col span={8}>
                <Statistic
                  title="멀티 에이전트"
                  value={multi_agent_system.total_agents}
                  suffix="개"
                  prefix={<TeamOutlined />}
                />
              </Col>
            </Row>
          </Card>

          {/* 처리 모드 */}
          <Card title="처리 모드" extra={<ShareAltOutlined />}>
            <Row gutter={[16, 16]}>
              {system_integration.processing_modes.map((mode, index) => (
                <Col xs={24} sm={12} md={8} key={index}>
                  <Card size="small" style={{ textAlign: 'center' }}>
                    <Title level={5}>{mode.name}</Title>
                    <Text type="secondary">{mode.description}</Text>
                  </Card>
                </Col>
              ))}
            </Row>
          </Card>

          {/* 멀티 에이전트 시스템 */}
          <Card title="멀티 에이전트 시스템" extra={<TeamOutlined />}>
            <Row gutter={[16, 16]}>
              {Object.entries(multi_agent_system.agent_types).map(([key, agent]) => (
                <Col xs={24} sm={12} lg={8} key={key}>
                  <Card size="small">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                      <Title level={5} style={{ margin: 0 }}>{agent.name}</Title>
                      <Tag color={getStatusColor(agent.status)}>{agent.status}</Tag>
                    </div>
                    <Paragraph style={{ fontSize: '12px', color: '#666', margin: '8px 0' }}>
                      {agent.description}
                    </Paragraph>
                    <div style={{ fontSize: '11px', color: '#999' }}>
                      <strong>역할:</strong> {agent.capabilities.join(', ')}
                    </div>
                  </Card>
                </Col>
              ))}
            </Row>
          </Card>

          {/* 워크플로 */}
          <Card title="멀티 에이전트 워크플로" extra={<ShareAltOutlined />}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap' }}>
              {multi_agent_system.workflow.stages.map((stage, index) => (
                <React.Fragment key={stage.order}>
                  <div style={{ textAlign: 'center', margin: '8px' }}>
                    <div style={{ 
                      width: '60px', 
                      height: '60px', 
                      borderRadius: '50%', 
                      backgroundColor: '#1890ff', 
                      color: 'white', 
                      display: 'flex', 
                      alignItems: 'center', 
                      justifyContent: 'center',
                      fontSize: '18px',
                      fontWeight: 'bold',
                      margin: '0 auto 8px'
                    }}>
                      {stage.order}
                    </div>
                    <Text strong style={{ fontSize: '12px' }}>{stage.name}</Text>
                  </div>
                  {index < multi_agent_system.workflow.stages.length - 1 && (
                    <div style={{ fontSize: '20px', color: '#1890ff', margin: '0 8px' }}>→</div>
                  )}
                </React.Fragment>
              ))}
            </div>
          </Card>

          {/* 문서 유형별 에이전트 */}
          <Card title="문서 유형별 에이전트" extra={<FileTextOutlined />}>
            <Row gutter={[16, 16]}>
              {Object.entries(document_agent_system.type_agents).map(([key, agent]) => (
                <Col xs={24} sm={12} lg={6} key={key}>
                  <Card size="small">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                      <Title level={5} style={{ margin: 0 }}>{agent.type.toUpperCase()}</Title>
                      <Tag color={getStatusColor(agent.status)}>{agent.status}</Tag>
                    </div>
                    <div style={{ fontSize: '12px', color: '#666' }}>
                      <strong>파일 수:</strong> {agent.file_count}개
                    </div>
                    {agent.specialized_config?.specialized_keywords?.length > 0 && (
                      <div style={{ fontSize: '11px', color: '#999', marginTop: '8px' }}>
                        <strong>키워드:</strong> {agent.specialized_config.specialized_keywords.slice(0, 3).join(', ')}
                        {agent.specialized_config.specialized_keywords.length > 3 && '...'}
                      </div>
                    )}
                  </Card>
                </Col>
              ))}
            </Row>
          </Card>
        </Space>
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
                <CloudServerOutlined style={{ marginRight: 8, color: '#fa8c16' }} />
                시스템 모니터링
              </Title>
              <Text type="secondary">실시간 시스템 상태 및 에이전트 성능을 모니터링합니다.</Text>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
              <Text type="secondary">마지막 업데이트: {lastUpdate}</Text>
              <button
                onClick={() => {
                  fetchSystemData();
                  fetchAgentArchitecture();
                }}
                style={{
                  background: 'none',
                  border: 'none',
                  color: '#1890ff',
                  cursor: 'pointer',
                  fontSize: '16px'
                }}
              >
                <ReloadOutlined />
              </button>
            </div>
          </div>
        </Card>

        {/* 에이전트 시스템 탭 */}
        <Tabs 
          activeKey={activeTab} 
          onChange={setActiveTab}
          items={[
            {
              key: 'system',
              label: '시스템 상태',
              children: (
                <div style={{ padding: '20px' }}>
                  <Space direction="vertical" style={{ width: '100%' }} size="large">
                    {(() => {
                      if (!systemData) return <Spin size="large" />;
                      const { 
                        system_resources, 
                        file_statistics, 
                        vector_db_info, 
                        image_statistics, 
                        llm_server_status 
                      } = systemData;
                      return (
                        <>
                    {/* 시스템 리소스 */}
                    <Row gutter={[16, 16]}>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="CPU 사용량" extra={<CloudServerOutlined />}>
                          <Progress
                            percent={system_resources.cpu.usage_percent}
                            status={system_resources.cpu.usage_percent > 80 ? 'exception' : 'active'}
                            strokeColor={{
                              '0%': '#108ee9',
                              '100%': '#87d068',
                            }}
                          />
                          <Text type="secondary">{system_resources.cpu.count}개 코어</Text>
                        </Card>
                      </Col>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="메모리 사용량" extra={<DatabaseOutlined />}>
                          <Progress
                            percent={system_resources.memory.usage_percent}
                            status={system_resources.memory.usage_percent > 85 ? 'exception' : 'active'}
                            strokeColor={{
                              '0%': '#108ee9',
                              '100%': '#87d068',
                            }}
                          />
                          <Text type="secondary">
                            {(system_resources.memory.used / 1024 / 1024 / 1024).toFixed(1)} GB / {(system_resources.memory.total / 1024 / 1024 / 1024).toFixed(1)} GB
                          </Text>
                        </Card>
                      </Col>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="디스크 사용량" extra={<DatabaseOutlined />}>
                          <Progress
                            percent={system_resources.disk.usage_percent}
                            status={system_resources.disk.usage_percent > 90 ? 'exception' : 'active'}
                            strokeColor={{
                              '0%': '#108ee9',
                              '100%': '#87d068',
                            }}
                            format={(percent) => `${percent.toFixed(2)}%`}
                          />
                          <Text type="secondary">
                            {(system_resources.disk.used / 1024 / 1024 / 1024).toFixed(2)} GB / {(system_resources.disk.total / 1024 / 1024 / 1024).toFixed(2)} GB
                          </Text>
                        </Card>
                      </Col>
                    </Row>

                    {/* 파일 및 벡터 통계 */}
                    <Row gutter={[16, 16]}>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="파일 통계" extra={<FileTextOutlined />}>
                          <Statistic
                            title="총 파일 수"
                            value={file_statistics.total_files}
                            suffix="개"
                          />
                          <Statistic
                            title="총 파일 크기"
                            value={(file_statistics.total_size / 1024 / 1024).toFixed(1)}
                            suffix="MB"
                          />
                        </Card>
                      </Col>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="벡터 DB" extra={<DatabaseOutlined />}>
                          <Statistic
                            title="총 벡터 수"
                            value={vector_db_info.total_vectors}
                            suffix="개"
                          />
                          <Statistic
                            title="인덱스 크기"
                            value={(vector_db_info.total_size / 1024 / 1024).toFixed(1)}
                            suffix="MB"
                          />
                        </Card>
                      </Col>
                      <Col xs={24} sm={12} md={8}>
                        <Card title="이미지 통계" extra={<FileTextOutlined />}>
                          <Statistic
                            title="총 이미지 수"
                            value={image_statistics.total_images}
                            suffix="개"
                          />
                          <div style={{ marginTop: '16px' }}>
                            {Object.entries(image_statistics.images_by_type).map(([type, count]) => (
                              <div key={type} style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                                <Text>{type}:</Text>
                                <Text strong>{count}개</Text>
                              </div>
                            ))}
                          </div>
                        </Card>
                      </Col>
                    </Row>

                    {/* LLM 서버 상태 */}
                    <Row gutter={[16, 16]}>
                      <Col xs={24}>
                        <Card title="LLM 서버 상태" extra={<CloudOutlined />}>
                          <Row gutter={[16, 16]}>
                            <Col xs={24} sm={12} md={6}>
                              <Statistic
                                title="상태"
                                value={llm_server_status.status}
                                prefix={
                                  llm_server_status.status === 'online' ? 
                                    <CheckCircleOutlined style={{ color: '#52c41a' }} /> :
                                    <CloseCircleOutlined style={{ color: '#ff4d4f' }} />
                                }
                              />
                            </Col>
                            <Col xs={24} sm={12} md={6}>
                              <Statistic
                                title="응답 시간"
                                value={llm_server_status.response_time}
                                suffix="ms"
                              />
                            </Col>
                            <Col xs={24} sm={12} md={6}>
                              <Statistic
                                title="사용 가능 모델"
                                value={llm_server_status.total_models}
                                suffix="개"
                              />
                            </Col>
                            <Col xs={24} sm={12} md={6}>
                              <div>
                                <Text>LLM 모델: </Text>
                                <Tag color={llm_server_status.llm_model_available ? 'green' : 'red'}>
                                  {llm_server_status.llm_model_available ? '사용 가능' : '사용 불가'}
                                </Tag>
                              </div>
                              <div style={{ marginTop: '8px' }}>
                                <Text>임베딩 모델: </Text>
                                <Tag color={llm_server_status.embedding_model_available ? 'green' : 'red'}>
                                  {llm_server_status.embedding_model_available ? '사용 가능' : '사용 불가'}
                                </Tag>
                              </div>
                            </Col>
                          </Row>
                          {llm_server_status.status !== 'online' && (
                            <Alert
                              message="LLM 서버 연결 오류"
                              description={llm_server_status.error_message}
                              type="error"
                              showIcon
                              style={{ marginTop: '16px' }}
                            />
                          )}
                        </Card>
                      </Col>
                    </Row>

                    {/* 업로드된 파일 목록 */}
                    <Row gutter={[16, 16]}>
                      <Col xs={24}>
                        <Card title="업로드된 파일 목록" extra={<FileTextOutlined />}>
                          <Table
                            columns={[
                              {
                                title: '파일명',
                                dataIndex: 'filename',
                                key: 'filename',
                                ellipsis: true,
                              },
                              {
                                title: '크기',
                                dataIndex: 'size',
                                key: 'size',
                                render: (size) => `${(size / 1024 / 1024).toFixed(2)} MB`,
                              },
                              {
                                title: '업로드일',
                                dataIndex: 'upload_date',
                                key: 'upload_date',
                              },
                              {
                                title: '수정일',
                                dataIndex: 'modification_time',
                                key: 'modification_time',
                                render: (time) => new Date(time).toLocaleString(),
                              },
                            ]}
                            dataSource={file_statistics.files_info}
                            rowKey="filename"
                            pagination={false}
                            size="small"
                          />
                        </Card>
                      </Col>
                    </Row>
                        </>
                      );
                    })()}
                  </Space>
                </div>
              ),
            },
            {
              key: 'agents',
              label: '에이전트 구성도',
              children: renderAgentArchitecture(),
            },
          ]}
        />
      </Space>
    </div>
  );
};

export default Monitoring; 