import React, { useState, useEffect } from 'react';
import { Card, Table, Button, Modal, Form, InputNumber, Input, Select, message, Space, Typography, Tag, Collapse, Divider } from 'antd';
import { SettingOutlined, EditOutlined, SaveOutlined, UndoOutlined, EyeOutlined, PlusOutlined } from '@ant-design/icons';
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
    form.setFieldsValue({
      ...strategy,
      separators: strategy.separators.join(',')
    });
    setIsModalVisible(true);
  };

  const handleSave = async () => {
    try {
      setLoading(true);
      const values = await form.validateFields();
      
      // TODO: 실제로는 백엔드에 저장하는 API를 호출해야 함
      // 현재는 클라이언트 측에서만 업데이트
      const updatedStrategy = {
        ...values,
        separators: values.separators.split(',').map(s => s.trim())
      };
      
      setStrategies(prev => ({
        ...prev,
        [editingStrategy.docType]: updatedStrategy
      }));
      
      message.success('임베딩 전략이 저장되었습니다.');
      setIsModalVisible(false);
      setEditingStrategy(null);
    } catch (error) {
      message.error('저장에 실패했습니다.');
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
      width: '20%',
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
      width: '25%',
      render: (_, record) => (
        <div>
          <div>크기: <strong>{record.chunk_size}자</strong></div>
          <div>오버랩: <strong>{record.chunk_overlap}자</strong></div>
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
          method === 'legal_based' ? 'green' : 'default'
        }>
          {method}
        </Tag>
      ),
    },
    {
      title: '구분자',
      dataIndex: 'separators',
      key: 'separators',
      width: '20%',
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
      title: '설명',
      dataIndex: 'description',
      key: 'description',
      ellipsis: true,
    },
    {
      title: '작업',
      key: 'actions',
      width: '120px',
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
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '16px', marginBottom: '16px' }}>
                    <div>
                      <Text type="secondary">청크 크기:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.chunk_size}자</div>
                    </div>
                    <div>
                      <Text type="secondary">청크 오버랩:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.chunk_overlap}자</div>
                    </div>
                    <div>
                      <Text type="secondary">분할 방식:</Text>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{strategy.splitting_method}</div>
                    </div>
                  </div>
                  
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
        width={600}
        confirmLoading={loading}
        okText="저장"
        cancelText="취소"
      >
        <Form
          form={form}
          layout="vertical"
          style={{ marginTop: '20px' }}
        >
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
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
          </div>
          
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
            </Select>
          </Form.Item>
          
          <Form.Item
            name="description"
            label="설명"
            rules={[{ required: true, message: '설명을 입력해주세요' }]}
          >
            <TextArea rows={3} placeholder="전략에 대한 설명을 입력하세요" />
          </Form.Item>
        </Form>
      </Modal>
    </div>
  );
};

export default EmbeddingStrategy; 