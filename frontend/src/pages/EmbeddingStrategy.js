import React, { useState, useEffect } from 'react';
import { Card, Table, Button, Modal, Form, InputNumber, Input, Select, message, Space, Typography, Tag, Collapse, Divider, Switch, Row, Col, Tooltip } from 'antd';
import { SettingOutlined, EditOutlined, SaveOutlined, UndoOutlined, EyeOutlined, PlusOutlined, InfoCircleOutlined, CodeOutlined } from '@ant-design/icons';
import axios from 'axios';

const { Title, Text } = Typography;
const { Option } = Select;
const { Panel } = Collapse;
const { TextArea } = Input;

const EmbeddingStrategy = () => {
  const [strategies, setStrategies] = useState({});
  const [documentTypes, setDocumentTypes] = useState([]);
  const [editingStrategy, setEditingStrategy] = useState(null);
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [form] = Form.useForm();
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetchStrategies();
    fetchDocumentTypes();
  }, []);

  const fetchStrategies = async () => {
    try {
      const response = await axios.get('/api/embedding-strategies');
      setStrategies(response.data.embedding_strategies || {});
    } catch (error) {
      message.error('임베딩 전략을 불러오는데 실패했습니다.');
    }
  };

  const fetchDocumentTypes = async () => {
    try {
      const response = await axios.get('/api/document-types');
      setDocumentTypes(response.data.document_types || []);
    } catch (error) {
      message.error('문서 유형을 불러오는데 실패했습니다.');
    }
  };

  const handleEdit = (docType) => {
    const strategy = strategies[docType];
    setEditingStrategy({ docType, ...strategy });
    
    // 폼 초기값 설정
    const formValues = {
      ...strategy,
      separators: strategy.separators.join(','),
      regex_patterns: strategy.regex_patterns ? strategy.regex_patterns.join('\n') : '',
      use_regex: strategy.chunking_options?.use_regex || false,
      preserve_structure: strategy.chunking_options?.preserve_structure || false,
      smart_boundaries: strategy.chunking_options?.smart_boundaries || false,
      min_chunk_size: strategy.chunking_options?.min_chunk_size || 200,
      max_chunk_size: strategy.chunking_options?.max_chunk_size || 2000,
      legal_structure: strategy.chunking_options?.legal_structure || false
    };
    
    form.setFieldsValue(formValues);
    setIsModalVisible(true);
  };

  const handleSave = async () => {
    try {
      setLoading(true);
      const values = await form.validateFields();
      
      // 정규식 패턴 처리
      const regex_patterns = values.regex_patterns
        ? values.regex_patterns.split('\n').map(p => p.trim()).filter(p => p)
        : [];
      
      // 청킹 옵션 구성
      const chunking_options = {
        use_regex: values.use_regex,
        preserve_structure: values.preserve_structure,
        smart_boundaries: values.smart_boundaries,
        min_chunk_size: values.min_chunk_size,
        max_chunk_size: values.max_chunk_size,
        legal_structure: values.legal_structure
      };
      
      const updatedStrategy = {
        ...values,
        separators: values.separators.split(',').map(s => s.trim()),
        regex_patterns,
        chunking_options
      };
      
      // 백엔드 API 호출
      await axios.put(`/api/embedding-strategies/${editingStrategy.docType}`, updatedStrategy);
      
      // 로컬 상태 업데이트
      setStrategies(prev => ({
        ...prev,
        [editingStrategy.docType]: updatedStrategy
      }));
      
      message.success('임베딩 전략이 저장되었습니다.');
      setIsModalVisible(false);
      setEditingStrategy(null);
    } catch (error) {
      console.error('저장 오류:', error);
      message.error(`저장에 실패했습니다: ${error.response?.data?.detail || error.message}`);
    } finally {
      setLoading(false);
    }
  };

  const getDocumentTypeLabel = (docType) => {
    const type = documentTypes.find(t => t.value === docType);
    return type ? type.label : docType;
  };

  const columns = [
    {
      title: '문서 유형',
      dataIndex: 'docType',
      key: 'docType',
      width: '15%',
      render: (docType) => (
        <div>
          <div style={{ fontWeight: 'bold', fontSize: '14px' }}>
            {getDocumentTypeLabel(docType)}
          </div>
          <div style={{ fontSize: '12px', color: '#666' }}>
            {docType}
          </div>
        </div>
      ),
    },
    {
      title: '청크 설정',
      key: 'chunkSettings',
      width: '20%',
      render: (_, record) => (
        <div>
          <div>크기: <strong>{record.chunk_size}자</strong></div>
          <div>오버랩: <strong>{record.chunk_overlap}자</strong></div>
          {record.chunking_options?.use_regex && (
            <div style={{ marginTop: '4px' }}>
              <Tag color="green" size="small">
                <CodeOutlined /> 정규식 분할
              </Tag>
            </div>
          )}
        </div>
      ),
    },
    {
      title: '분할 방식',
      dataIndex: 'splitting_method',
      key: 'splitting_method',
      width: '15%',
      render: (method) => (
        <Tag color={
          method === 'requirement_based' ? 'blue' :
          method === 'legal_based' ? 'green' :
          method === 'business_based' ? 'orange' :
          method === 'manual_based' ? 'purple' :
          method === 'specification_based' ? 'cyan' :
          method === 'report_based' ? 'magenta' : 'default'
        }>
          {method}
        </Tag>
      ),
    },
    {
      title: '정규식 패턴',
      key: 'regex_patterns',
      width: '20%',
      render: (_, record) => (
        <div>
          {record.regex_patterns && record.regex_patterns.length > 0 ? (
            <div>
              {record.regex_patterns.slice(0, 2).map((pattern, index) => (
                <Tag key={index} size="small" style={{ margin: '1px', fontFamily: 'monospace' }}>
                  {pattern.length > 20 ? pattern.substring(0, 20) + '...' : pattern}
                </Tag>
              ))}
              {record.regex_patterns.length > 2 && (
                <Tag size="small">+{record.regex_patterns.length - 2}</Tag>
              )}
            </div>
          ) : (
            <Text type="secondary" style={{ fontSize: '12px' }}>정규식 미사용</Text>
          )}
        </div>
      ),
    },
    {
      title: '구분자',
      dataIndex: 'separators',
      key: 'separators',
      width: '15%',
      render: (separators) => (
        <div>
          {separators.slice(0, 3).map((sep, index) => (
            <Tag key={index} size="small" style={{ margin: '1px' }}>
              {sep === '\n\n' ? '\\n\\n' : sep === '\n' ? '\\n' : sep === ' ' ? 'space' : sep || 'empty'}
            </Tag>
          ))}
          {separators.length > 3 && <Tag size="small">+{separators.length - 3}</Tag>}
        </div>
      ),
    },
    {
      title: '작업',
      key: 'actions',
      width: '100px',
      render: (_, record) => (
        <Space>
          <Button
            type="link"
            icon={<EditOutlined />}
            onClick={() => handleEdit(record.docType)}
            size="small"
          >
            편집
          </Button>
        </Space>
      ),
    },
  ];

  const tableData = Object.entries(strategies).map(([docType, strategy]) => ({
    key: docType,
    docType,
    ...strategy,
  }));

  return (
    <div style={{ padding: '20px' }}>
      <Space direction="vertical" style={{ width: '100%' }} size="large">
        {/* 헤더 */}
        <Card>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <Title level={3} style={{ margin: 0, display: 'flex', alignItems: 'center' }}>
                <SettingOutlined style={{ marginRight: '8px', color: '#52c41a' }} />
                임베딩 전략 관리
              </Title>
              <Text type="secondary">
                문서 유형별 임베딩 전략을 관리하고 수정할 수 있습니다.
              </Text>
            </div>
          </div>
        </Card>

        {/* 전략 목록 테이블 */}
        <Card title="문서 유형별 임베딩 전략">
          <Table
            columns={columns}
            dataSource={tableData}
            pagination={{
              pageSize: 10,
              showSizeChanger: true,
              showQuickJumper: true,
              showTotal: (total, range) =>
                `${range[0]}-${range[1]} / 총 ${total}개`,
            }}
            size="middle"
          />
        </Card>

        {/* 전략 상세 정보 */}
        <Card title="전략 상세 정보">
          <Collapse ghost>
            {Object.entries(strategies).map(([docType, strategy]) => (
              <Panel
                header={
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>
                      <strong>{getDocumentTypeLabel(docType)}</strong> - {strategy.description}
                    </span>
                    <div style={{ display: 'flex', gap: '8px' }}>
                      <Tag>{strategy.chunk_size}/{strategy.chunk_overlap}</Tag>
                      <Tag color="blue">{strategy.splitting_method}</Tag>
                      {strategy.chunking_options?.use_regex && (
                        <Tag color="green">
                          <CodeOutlined /> 정규식
                        </Tag>
                      )}
                    </div>
                  </div>
                }
                key={docType}
                extra={
                  <Button
                    type="text"
                    icon={<EditOutlined />}
                    onClick={(e) => {
                      e.stopPropagation();
                      handleEdit(docType);
                    }}
                    size="small"
                  />
                }
              >
                <div style={{ padding: '16px', backgroundColor: '#f9f9f9', borderRadius: '8px' }}>
                  <Row gutter={16} style={{ marginBottom: '16px' }}>
                    <Col span={6}>
                      <Text type="secondary">청크 크기:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.chunk_size}자</div>
                    </Col>
                    <Col span={6}>
                      <Text type="secondary">청크 오버랩:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.chunk_overlap}자</div>
                    </Col>
                    <Col span={6}>
                      <Text type="secondary">분할 방식:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.splitting_method}</div>
                    </Col>
                    <Col span={6}>
                      <Text type="secondary">정규식 사용:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>
                        {strategy.chunking_options?.use_regex ? '예' : '아니오'}
                      </div>
                    </Col>
                  </Row>
                  
                  <div style={{ marginBottom: '12px' }}>
                    <Text type="secondary">구분자:</Text>
                    <div style={{ marginTop: '4px' }}>
                      {strategy.separators.map((sep, index) => (
                        <Tag key={index} style={{ margin: '2px' }}>
                          {sep === '\n\n' ? '\\n\\n' : sep === '\n' ? '\\n' : sep === ' ' ? 'space' : sep || 'empty'}
                        </Tag>
                      ))}
                    </div>
                  </div>
                  
                  {strategy.regex_patterns && strategy.regex_patterns.length > 0 && (
                    <div style={{ marginBottom: '12px' }}>
                      <Text type="secondary">정규식 패턴:</Text>
                      <div style={{ marginTop: '4px' }}>
                        {strategy.regex_patterns.map((pattern, index) => (
                          <Tag key={index} style={{ margin: '2px', fontFamily: 'monospace' }}>
                            {pattern}
                          </Tag>
                        ))}
                      </div>
                    </div>
                  )}
                  
                  {strategy.chunking_options && (
                    <div style={{ marginBottom: '12px' }}>
                      <Text type="secondary">고급 옵션:</Text>
                      <div style={{ marginTop: '4px' }}>
                        {strategy.chunking_options.preserve_structure && (
                          <Tag color="blue" style={{ margin: '2px' }}>구조 보존</Tag>
                        )}
                        {strategy.chunking_options.smart_boundaries && (
                          <Tag color="orange" style={{ margin: '2px' }}>스마트 경계</Tag>
                        )}
                        {strategy.chunking_options.legal_structure && (
                          <Tag color="purple" style={{ margin: '2px' }}>법령 구조</Tag>
                        )}
                        <Tag style={{ margin: '2px' }}>
                          최소: {strategy.chunking_options.min_chunk_size}자
                        </Tag>
                        <Tag style={{ margin: '2px' }}>
                          최대: {strategy.chunking_options.max_chunk_size}자
                        </Tag>
                      </div>
                    </div>
                  )}
                  
                  <div>
                    <Text type="secondary">설명:</Text>
                    <div style={{ marginTop: '4px', fontSize: '14px' }}>{strategy.description}</div>
                  </div>
                </div>
              </Panel>
            ))}
          </Collapse>
        </Card>
      </Space>

      {/* 편집 모달 */}
      <Modal
        title={
          <div style={{ display: 'flex', alignItems: 'center' }}>
            <EditOutlined style={{ marginRight: '8px' }} />
            임베딩 전략 편집: {editingStrategy && getDocumentTypeLabel(editingStrategy.docType)}
          </div>
        }
        open={isModalVisible}
        onOk={handleSave}
        onCancel={() => {
          setIsModalVisible(false);
          setEditingStrategy(null);
        }}
        width={800}
        confirmLoading={loading}
        okText="저장"
        cancelText="취소"
      >
        <Form
          form={form}
          layout="vertical"
          style={{ marginTop: '20px' }}
        >
          {/* 기본 설정 */}
          <Card size="small" title="기본 설정" style={{ marginBottom: '16px' }}>
            <Row gutter={16}>
              <Col span={12}>
                <Form.Item
                  name="chunk_size"
                  label="청크 크기 (글자 수)"
                  rules={[{ required: true, message: '청크 크기를 입력해주세요' }]}
                >
                  <InputNumber
                    min={100}
                    max={5000}
                    step={100}
                    style={{ width: '100%' }}
                    placeholder="1000"
                  />
                </Form.Item>
              </Col>
              <Col span={12}>
                <Form.Item
                  name="chunk_overlap"
                  label="청크 오버랩 (글자 수)"
                  rules={[{ required: true, message: '청크 오버랩을 입력해주세요' }]}
                >
                  <InputNumber
                    min={0}
                    max={1000}
                    step={50}
                    style={{ width: '100%' }}
                    placeholder="200"
                  />
                </Form.Item>
              </Col>
            </Row>
            
            <Form.Item
              name="separators"
              label="분할 구분자 (쉼표로 구분)"
              rules={[{ required: true, message: '구분자를 입력해주세요' }]}
            >
              <Input placeholder="\\n\\n,\\n, ," />
            </Form.Item>
            
            <Form.Item
              name="splitting_method"
              label="분할 방식"
              rules={[{ required: true, message: '분할 방식을 선택해주세요' }]}
            >
              <Select placeholder="분할 방식을 선택하세요">
                <Option value="general">일반 분할</Option>
                <Option value="requirement_based">요구사항 기반</Option>
                <Option value="legal_based">법령 기반</Option>
                <Option value="business_based">비즈니스 기반</Option>
                <Option value="manual_based">매뉴얼 기반</Option>
                <Option value="specification_based">명세서 기반</Option>
                <Option value="report_based">보고서 기반</Option>
              </Select>
            </Form.Item>
            
            <Form.Item
              name="description"
              label="설명"
              rules={[{ required: true, message: '설명을 입력해주세요' }]}
            >
              <TextArea rows={2} placeholder="전략에 대한 설명을 입력하세요" />
            </Form.Item>
          </Card>

          {/* 정규식 설정 */}
          <Card size="small" title={
            <span>
              <CodeOutlined style={{ marginRight: '8px' }} />
              정규식 기반 분할 설정
              <Tooltip title="정규식을 사용하여 문서의 구조를 인식하고 더 정확한 청킹을 수행합니다">
                <InfoCircleOutlined style={{ marginLeft: '8px', color: '#1890ff' }} />
              </Tooltip>
            </span>
          } style={{ marginBottom: '16px' }}>
            <Form.Item
              name="use_regex"
              label="정규식 분할 사용"
              valuePropName="checked"
            >
              <Switch />
            </Form.Item>
            
            <Form.Item
              noStyle
              shouldUpdate={(prevValues, currentValues) => prevValues.use_regex !== currentValues.use_regex}
            >
              {({ getFieldValue }) => {
                const useRegex = getFieldValue('use_regex');
                return useRegex ? (
                  <>
                    <Form.Item
                      name="regex_patterns"
                      label={
                        <span>
                          정규식 패턴 (한 줄에 하나씩)
                          <Tooltip title="문서의 구조를 인식하는 정규식 패턴을 입력하세요. 예: ^제\\s*\\d+\\s*조">
                            <InfoCircleOutlined style={{ marginLeft: '8px', color: '#1890ff' }} />
                          </Tooltip>
                        </span>
                      }
                    >
                      <TextArea 
                        rows={4} 
                        placeholder={`^제\\s*\\d+\\s*조
^[①②③④⑤⑥⑦⑧⑨⑩]
^\\d+\\.\\s*[가-힣a-zA-Z\\s]+`}
                        style={{ fontFamily: 'monospace' }}
                      />
                    </Form.Item>
                    
                    <Row gutter={16}>
                      <Col span={12}>
                        <Form.Item
                          name="min_chunk_size"
                          label="최소 청크 크기"
                        >
                          <InputNumber
                            min={50}
                            max={1000}
                            step={50}
                            style={{ width: '100%' }}
                            placeholder="200"
                          />
                        </Form.Item>
                      </Col>
                      <Col span={12}>
                        <Form.Item
                          name="max_chunk_size"
                          label="최대 청크 크기"
                        >
                          <InputNumber
                            min={500}
                            max={5000}
                            step={100}
                            style={{ width: '100%' }}
                            placeholder="2000"
                          />
                        </Form.Item>
                      </Col>
                    </Row>
                    
                    <Row gutter={16}>
                      <Col span={8}>
                        <Form.Item
                          name="preserve_structure"
                          label="구조 보존"
                          valuePropName="checked"
                        >
                          <Switch />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item
                          name="smart_boundaries"
                          label="스마트 경계"
                          valuePropName="checked"
                        >
                          <Switch />
                        </Form.Item>
                      </Col>
                      <Col span={8}>
                        <Form.Item
                          name="legal_structure"
                          label="법령 구조"
                          valuePropName="checked"
                        >
                          <Switch />
                        </Form.Item>
                      </Col>
                    </Row>
                  </>
                ) : null;
              }}
            </Form.Item>
          </Card>
        </Form>
      </Modal>
    </div>
  );
};

export default EmbeddingStrategy; 