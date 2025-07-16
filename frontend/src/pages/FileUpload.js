import React, { useState, useEffect } from 'react';
import { Upload, Button, Table, Card, Progress, message, Modal, Typography, Space, Popconfirm, Select, Divider, InputNumber, Input, Switch, Collapse, Tag } from 'antd';
import { InboxOutlined, DeleteOutlined, EyeOutlined, ClearOutlined, FileTextOutlined, SettingOutlined, EditOutlined, SaveOutlined, UndoOutlined } from '@ant-design/icons';
import axios from 'axios';

const { Dragger } = Upload;
const { Title, Text } = Typography;
const { Option } = Select;
const { Panel } = Collapse;
const { TextArea } = Input;

const FileUpload = () => {
  const [fileList, setFileList] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [chunksModal, setChunksModal] = useState({ visible: false, chunks: [], filename: '' });
  const [selectedDocumentType, setSelectedDocumentType] = useState('general');
  const [documentTypes, setDocumentTypes] = useState([]);
  const [embeddingStrategies, setEmbeddingStrategies] = useState({});
  const [currentStrategy, setCurrentStrategy] = useState(null);
  const [customStrategy, setCustomStrategy] = useState(null);
  const [isCustomMode, setIsCustomMode] = useState(false);
  const [strategyEditMode, setStrategyEditMode] = useState(false);

  const fetchUploadedFiles = async () => {
    try {
      const response = await axios.get('/api/files');
      setUploadedFiles(response.data.files || []);
    } catch (error) {
      message.error('파일 목록을 불러오는데 실패했습니다.');
    }
  };

  const fetchDocumentTypes = async () => {
    try {
      const response = await axios.get('/api/document-types');
      setDocumentTypes(response.data.document_types || []);
    } catch (error) {
      console.error('문서 유형 목록을 불러오는데 실패했습니다:', error);
      // 기본 문서 유형 설정
      setDocumentTypes([
        { value: 'general', label: '일반 문서', description: '기타 일반적인 문서' }
      ]);
    }
  };

  const fetchEmbeddingStrategies = async () => {
    try {
      const response = await axios.get('/api/embedding-strategies');
      setEmbeddingStrategies(response.data.embedding_strategies || {});
    } catch (error) {
      console.error('임베딩 전략을 불러오는데 실패했습니다:', error);
    }
  };

  const handleDocumentTypeChange = (docType) => {
    setSelectedDocumentType(docType);
    const strategy = embeddingStrategies[docType];
    if (strategy) {
      setCurrentStrategy(strategy);
      setCustomStrategy({
        chunk_size: strategy.chunk_size,
        chunk_overlap: strategy.chunk_overlap,
        separators: strategy.separators.join(','),
        splitting_method: strategy.splitting_method,
        description: strategy.description
      });
    }
    setIsCustomMode(false);
    setStrategyEditMode(false);
  };

  const handleCustomStrategyChange = (field, value) => {
    setCustomStrategy(prev => ({
      ...prev,
      [field]: value
    }));
  };

  const resetToOriginalStrategy = () => {
    const strategy = embeddingStrategies[selectedDocumentType];
    if (strategy) {
      setCustomStrategy({
        chunk_size: strategy.chunk_size,
        chunk_overlap: strategy.chunk_overlap,
        separators: strategy.separators.join(','),
        splitting_method: strategy.splitting_method,
        description: strategy.description
      });
    }
    setIsCustomMode(false);
    setStrategyEditMode(false);
  };

  useEffect(() => {
    fetchUploadedFiles();
    fetchDocumentTypes();
    fetchEmbeddingStrategies();
  }, []);

  const uploadProps = {
    multiple: false,
    accept: '.pdf',
    beforeUpload: (file) => {
      if (file.type !== 'application/pdf') {
        message.error('PDF 파일만 업로드 가능합니다.');
        return false;
      }
      if (file.size > 10 * 1024 * 1024) {
        message.error('파일 크기는 10MB를 초과할 수 없습니다.');
        return false;
      }
      setFileList([file]);
      return false;
    },
    fileList,
    onRemove: () => {
      setFileList([]);
    },
  };

  const handleUpload = async () => {
    if (fileList.length === 0) {
      message.error('업로드할 파일을 선택해주세요.');
      return;
    }

    setUploading(true);
    const formData = new FormData();
    formData.append('file', fileList[0]);
    formData.append('document_type', selectedDocumentType);

    try {
      let response;
      if (isCustomMode && customStrategy) {
        // 커스텀 전략으로 업로드
        formData.append('chunk_size', customStrategy.chunk_size);
        formData.append('chunk_overlap', customStrategy.chunk_overlap);
        formData.append('separators', customStrategy.separators);
        formData.append('splitting_method', customStrategy.splitting_method);
        formData.append('description', customStrategy.description);
        
        response = await axios.post('/api/upload-with-custom-strategy', formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        });
      } else {
        // 기본 전략으로 업로드
        response = await axios.post('/api/upload', formData, {
          headers: {
            'Content-Type': 'multipart/form-data',
          },
        });
      }

      message.success(`파일 업로드가 완료되었습니다! (${response.data.chunks_count}개 청크 생성)`);
      setFileList([]);
      await fetchUploadedFiles();
    } catch (error) {
      message.error(`업로드 실패: ${error.response?.data?.detail || error.message}`);
    } finally {
      setUploading(false);
    }
  };

  const handleViewChunks = async (filename) => {
    try {
      const response = await axios.get(`/api/file-chunks?filename=${filename}`);
      setChunksModal({
        visible: true,
        chunks: response.data.chunks || [],
        filename
      });
    } catch (error) {
      message.error('청크 데이터를 불러오는데 실패했습니다.');
    }
  };

  const handleResetVectorDB = async () => {
    try {
      await axios.post('/api/reset-vector-db');
      message.success('벡터 DB가 초기화되었습니다.');
      fetchUploadedFiles();
    } catch (error) {
      message.error('벡터 DB 초기화에 실패했습니다.');
    }
  };

  const handleDeleteAllFiles = async () => {
    try {
      await axios.post('/api/delete-all-files');
      message.success('모든 파일이 삭제되었습니다.');
      fetchUploadedFiles();
    } catch (error) {
      message.error('파일 삭제에 실패했습니다.');
    }
  };

  const formatBytes = (bytes) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const getDocumentTypeLabel = (documentType) => {
    const type = documentTypes.find(t => t.value === documentType);
    return type ? type.label : documentType;
  };

  const getDocumentTypeColor = (documentType) => {
    const colors = {
      'rfp': '#1890ff',
      'legal': '#722ed1',
      'technical': '#13c2c2',
      'business': '#52c41a',
      'manual': '#fa8c16',
      'specification': '#eb2f96',
      'report': '#f5222d',
      'general': '#666666'
    };
    return colors[documentType] || '#666666';
  };

  const columns = [
    {
      title: '파일명',
      dataIndex: 'filename',
      key: 'filename',
      ellipsis: true,
      width: '30%',
    },
    {
      title: '문서 유형',
      dataIndex: 'document_type',
      key: 'document_type',
      width: '15%',
      render: (documentType) => (
        <span style={{ 
          color: getDocumentTypeColor(documentType),
          fontWeight: 'bold',
          fontSize: '13px'
        }}>
          {getDocumentTypeLabel(documentType)}
        </span>
      ),
    },
    {
      title: '크기',
      dataIndex: 'size',
      key: 'size',
      width: '10%',
      render: (size) => formatBytes(size),
    },
    {
      title: '업로드일',
      dataIndex: 'upload_date',
      key: 'upload_date',
      width: '15%',
      render: (date) => new Date(date).toLocaleDateString('ko-KR'),
    },
    {
      title: '청크 수',
      dataIndex: 'chunks_count',
      key: 'chunks_count',
      width: '10%',
      render: (count) => <span>{count}개</span>,
    },
    {
      title: '작업',
      key: 'actions',
      width: '10%',
      render: (_, record) => (
        <Button
          type="link"
          icon={<EyeOutlined />}
          onClick={() => handleViewChunks(record.filename)}
        >
          청크 보기
        </Button>
      ),
    },
  ];

  const chunkColumns = [
    {
      title: '청크 ID',
      dataIndex: 'chunk_id',
      key: 'chunk_id',
      width: 200,
    },
    {
      title: '내용',
      dataIndex: 'content',
      key: 'content',
      ellipsis: true,
      render: (text) => (
        <span title={text}>
          {text.length > 100 ? `${text.substring(0, 100)}...` : text}
        </span>
      ),
    },
    {
      title: '타입',
      dataIndex: 'chunk_type',
      key: 'chunk_type',
      render: (type) => (
        <span style={{ 
          color: type === 'requirement' ? '#1890ff' : type === 'image' ? '#52c41a' : '#666' 
        }}>
          {type}
        </span>
      ),
    },
  ];

  return (
    <div style={{ padding: '20px' }}>
      {/* 페이지 헤더 */}
      <Card style={{ marginBottom: '24px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <div>
            <Title level={3} style={{ margin: 0, display: 'flex', alignItems: 'center' }}>
              <InboxOutlined style={{ marginRight: 8, color: '#1890ff' }} />
              파일 업로드
            </Title>
            <Text type="secondary">PDF 문서를 업로드하고 벡터화하여 질의응답에 활용하세요</Text>
          </div>
        </div>
      </Card>
      
      <Space direction="vertical" style={{ width: '100%' }} size="large">
        {/* 파일 업로드 영역 */}
        <Card title="PDF 파일 업로드" style={{ marginBottom: '20px' }}>
          {/* 문서 유형 선택 */}
          <div style={{ marginBottom: '24px', textAlign: 'left' }}>
            <Space direction="vertical" style={{ width: '100%', textAlign: 'left' }} size="middle">
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px', textAlign: 'left' }}>
                <FileTextOutlined style={{ color: '#1890ff', fontSize: '16px' }} />
                <Text strong style={{ fontSize: '16px', textAlign: 'left' }}>문서 유형 선택:</Text>
              </div>
              <Select
                value={selectedDocumentType}
                onChange={handleDocumentTypeChange}
                style={{ width: '100%', minHeight: '50px', textAlign: 'left' }}
                placeholder="문서 유형을 선택해주세요"
                size="large"
              >
                {documentTypes.map(type => (
                  <Option key={type.value} value={type.value}>
                    <div style={{ padding: '4px 0', textAlign: 'left' }}>
                      <div style={{ 
                        fontWeight: 'bold', 
                        fontSize: '14px', 
                        lineHeight: '1.4',
                        marginBottom: '2px',
                        textAlign: 'left'
                      }}>
                        {type.label}
                      </div>
                      <div style={{ 
                        fontSize: '12px', 
                        color: '#666', 
                        lineHeight: '1.3',
                        whiteSpace: 'normal',
                        wordBreak: 'break-all',
                        textAlign: 'left'
                      }}>
                        {type.description}
                      </div>
                    </div>
                  </Option>
                ))}
              </Select>
            </Space>
          </div>
          
          {/* 임베딩 전략 설정 */}
          {currentStrategy && (
            <div style={{ marginBottom: '24px' }}>
              <Space direction="vertical" style={{ width: '100%' }} size="middle">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <SettingOutlined style={{ color: '#52c41a', fontSize: '16px' }} />
                    <Text strong style={{ fontSize: '16px' }}>임베딩 전략 설정:</Text>
                    {isCustomMode && <Tag color="orange">커스텀 모드</Tag>}
                  </div>
                  <Space>
                    <Switch
                      checked={strategyEditMode}
                      onChange={setStrategyEditMode}
                      checkedChildren="편집"
                      unCheckedChildren="보기"
                    />
                    {strategyEditMode && (
                      <>
                        <Button
                          size="small"
                          icon={<SaveOutlined />}
                          onClick={() => setIsCustomMode(true)}
                          type="primary"
                        >
                          적용
                        </Button>
                        <Button
                          size="small"
                          icon={<UndoOutlined />}
                          onClick={resetToOriginalStrategy}
                        >
                          초기화
                        </Button>
                      </>
                    )}
                  </Space>
                </div>
                
                <Collapse ghost>
                  <Panel 
                    header={
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                        <span>{currentStrategy.description}</span>
                        <span style={{ fontSize: '12px', color: '#666' }}>
                          청크크기: {strategyEditMode ? customStrategy?.chunk_size : currentStrategy.chunk_size} | 
                          오버랩: {strategyEditMode ? customStrategy?.chunk_overlap : currentStrategy.chunk_overlap}
                        </span>
                      </div>
                    } 
                    key="1"
                  >
                    {strategyEditMode ? (
                      <div style={{ backgroundColor: '#f9f9f9', padding: '16px', borderRadius: '8px' }}>
                        <Space direction="vertical" style={{ width: '100%' }} size="middle">
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
                            <div>
                              <Text strong>청크 크기:</Text>
                              <InputNumber
                                value={customStrategy?.chunk_size}
                                onChange={(value) => handleCustomStrategyChange('chunk_size', value)}
                                min={100}
                                max={5000}
                                step={100}
                                style={{ width: '100%' }}
                                placeholder="청크 크기 (글자 수)"
                              />
                            </div>
                            <div>
                              <Text strong>청크 오버랩:</Text>
                              <InputNumber
                                value={customStrategy?.chunk_overlap}
                                onChange={(value) => handleCustomStrategyChange('chunk_overlap', value)}
                                min={0}
                                max={1000}
                                step={50}
                                style={{ width: '100%' }}
                                placeholder="청크 오버랩 (글자 수)"
                              />
                            </div>
                          </div>
                          
                          <div>
                            <Text strong>분할 구분자 (쉼표로 구분):</Text>
                            <Input
                              value={customStrategy?.separators}
                              onChange={(e) => handleCustomStrategyChange('separators', e.target.value)}
                              placeholder="\\n\\n,\\n, ,"
                              style={{ width: '100%' }}
                            />
                          </div>
                          
                          <div>
                            <Text strong>분할 방식:</Text>
                            <Select
                              value={customStrategy?.splitting_method}
                              onChange={(value) => handleCustomStrategyChange('splitting_method', value)}
                              style={{ width: '100%' }}
                            >
                              <Option value="general">일반 분할</Option>
                              <Option value="requirement_based">요구사항 기반</Option>
                              <Option value="legal_based">법령 기반</Option>
                            </Select>
                          </div>
                          
                          <div>
                            <Text strong>설명:</Text>
                            <TextArea
                              value={customStrategy?.description}
                              onChange={(e) => handleCustomStrategyChange('description', e.target.value)}
                              rows={2}
                              placeholder="전략 설명을 입력하세요"
                            />
                          </div>
                        </Space>
                      </div>
                    ) : (
                      <div style={{ backgroundColor: '#f6f8fa', padding: '16px', borderRadius: '8px' }}>
                        <Space direction="vertical" style={{ width: '100%' }} size="small">
                          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '16px' }}>
                            <div>
                              <Text type="secondary">청크 크기:</Text>
                              <div style={{ fontSize: '16px', fontWeight: 'bold' }}>
                                {currentStrategy.chunk_size}자
                              </div>
                            </div>
                            <div>
                              <Text type="secondary">청크 오버랩:</Text>
                              <div style={{ fontSize: '16px', fontWeight: 'bold' }}>
                                {currentStrategy.chunk_overlap}자
                              </div>
                            </div>
                            <div>
                              <Text type="secondary">분할 방식:</Text>
                              <div style={{ fontSize: '16px', fontWeight: 'bold' }}>
                                {currentStrategy.splitting_method}
                              </div>
                            </div>
                          </div>
                          
                          <div>
                            <Text type="secondary">구분자:</Text>
                            <div style={{ marginTop: '4px' }}>
                              {currentStrategy.separators.map((sep, index) => (
                                <Tag key={index} style={{ margin: '2px' }}>
                                  {sep === '\n\n' ? '\\n\\n' : sep === '\n' ? '\\n' : sep === ' ' ? 'space' : sep || 'empty'}
                                </Tag>
                              ))}
                            </div>
                          </div>
                        </Space>
                      </div>
                    )}
                  </Panel>
                </Collapse>
              </Space>
            </div>
          )}
          
          <Divider style={{ margin: '20px 0' }} />
          
          <div style={{ marginBottom: '24px' }}>
            <Dragger {...uploadProps}>
              <p className="ant-upload-drag-icon">
                <InboxOutlined />
              </p>
              <p className="ant-upload-text">파일을 이곳에 끌어다 놓거나 클릭하여 업로드</p>
              <p className="ant-upload-hint">
                PDF 파일만 업로드 가능합니다. 최대 파일 크기: 10MB
              </p>
            </Dragger>
          </div>
          
          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            <Button
              type="primary"
              onClick={handleUpload}
              disabled={fileList.length === 0}
              loading={uploading}
              size="large"
            >
              업로드
            </Button>
            
            <Popconfirm
              title="벡터 DB 초기화"
              description="모든 벡터 인덱스가 삭제됩니다. 계속하시겠습니까?"
              onConfirm={handleResetVectorDB}
              okText="확인"
              cancelText="취소"
            >
              <Button icon={<ClearOutlined />} size="large">
                벡터 DB 초기화
              </Button>
            </Popconfirm>
            
            <Popconfirm
              title="모든 파일 삭제"
              description="업로드된 모든 파일과 벡터 인덱스가 삭제됩니다. 계속하시겠습니까?"
              onConfirm={handleDeleteAllFiles}
              okText="확인"
              cancelText="취소"
            >
              <Button danger icon={<DeleteOutlined />} size="large">
                모든 파일 삭제
              </Button>
            </Popconfirm>
          </div>
        </Card>

        {/* 업로드된 파일 목록 */}
        <Card title="업로드된 파일 목록">
          <Table
            columns={columns}
            dataSource={uploadedFiles}
            rowKey="filename"
            pagination={{
              pageSize: 10,
              showSizeChanger: true,
              showQuickJumper: true,
              showTotal: (total, range) =>
                `${range[0]}-${range[1]} / 총 ${total}개`,
            }}
          />
        </Card>
      </Space>

      {/* 청크 보기 모달 */}
      <Modal
        title={`청크 목록 - ${chunksModal.filename}`}
        open={chunksModal.visible}
        onCancel={() => setChunksModal({ visible: false, chunks: [], filename: '' })}
        footer={null}
        width={800}
      >
        <Table
          columns={chunkColumns}
          dataSource={chunksModal.chunks}
          rowKey="chunk_id"
          pagination={{
            pageSize: 5,
            showSizeChanger: true,
          }}
          size="small"
        />
      </Modal>
    </div>
  );
};

export default FileUpload; 