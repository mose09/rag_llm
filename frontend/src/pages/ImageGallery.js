import React, { useState, useEffect } from 'react';
import { Card, Row, Col, Select, Spin, Typography, Modal, Tag, Space, Empty } from 'antd';
import { FileImageOutlined, EyeOutlined } from '@ant-design/icons';
import axios from 'axios';

const { Title, Text } = Typography;
const { Option } = Select;

const ImageGallery = () => {
  const [images, setImages] = useState([]);
  const [filteredImages, setFilteredImages] = useState([]);
  const [loading, setLoading] = useState(true);
  const [selectedType, setSelectedType] = useState('all');
  const [imageModal, setImageModal] = useState({ visible: false, image: null });

  useEffect(() => {
    fetchImages();
  }, []);

  useEffect(() => {
    filterImages();
  }, [images, selectedType]);

  const fetchImages = async () => {
    try {
      setLoading(true);
      const response = await axios.get('/api/images');
      setImages(response.data.images || []);
    } catch (error) {
      console.error('이미지 목록 조회 오류:', error);
    } finally {
      setLoading(false);
    }
  };

  const filterImages = () => {
    if (selectedType === 'all') {
      setFilteredImages(images);
    } else {
      setFilteredImages(images.filter(image => image.image_type === selectedType));
    }
  };

  const handleImageClick = (image) => {
    setImageModal({ visible: true, image });
  };

  const getImageTypeColor = (type) => {
    const colors = {
      'table': 'blue',
      'diagram': 'green',
      'graph': 'orange',
      'screenshot': 'purple',
      'unknown': 'default'
    };
    return colors[type] || 'default';
  };

  const getImageTypeLabel = (type) => {
    const labels = {
      'table': '표',
      'diagram': '다이어그램',
      'graph': '그래프',
      'screenshot': '스크린샷',
      'unknown': '기타'
    };
    return labels[type] || '기타';
  };

  const getImageTypes = () => {
    const types = [...new Set(images.map(img => img.image_type))];
    return types.map(type => ({
      value: type,
      label: getImageTypeLabel(type),
      count: images.filter(img => img.image_type === type).length
    }));
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '50px' }}>
        <Spin size="large" />
        <div style={{ marginTop: '20px' }}>
          <Text>이미지 목록을 불러오는 중...</Text>
        </div>
      </div>
    );
  }

  return (
    <div style={{ padding: '20px' }}>
      <Space direction="vertical" style={{ width: '100%' }} size="large">
        {/* 헤더 */}
        <Card>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <Title level={3} style={{ margin: 0, display: 'flex', alignItems: 'center' }}>
                <FileImageOutlined style={{ marginRight: 8, color: '#eb2f96' }} />
                이미지 갤러리
              </Title>
              <Text type="secondary">총 {filteredImages.length}개의 이미지</Text>
            </div>
            <Select
              value={selectedType}
              onChange={setSelectedType}
              style={{ width: 200 }}
            >
              <Option value="all">모든 타입 ({images.length})</Option>
              {getImageTypes().map(type => (
                <Option key={type.value} value={type.value}>
                  {type.label} ({type.count})
                </Option>
              ))}
            </Select>
          </div>
        </Card>

        {/* 이미지 그리드 */}
        <Card>
          {filteredImages.length === 0 ? (
            <Empty
              image={<FileImageOutlined style={{ fontSize: '64px', color: '#d9d9d9' }} />}
              description="이미지가 없습니다"
            />
          ) : (
            <Row gutter={[16, 16]}>
              {filteredImages.map((image, index) => (
                <Col key={image.image_id} xs={24} sm={12} md={8} lg={6}>
                  <Card
                    hoverable
                    cover={
                      <div style={{ height: '200px', overflow: 'hidden' }}>
                        <img
                          alt={image.caption}
                          src={image.base64_data}
                          style={{ 
                            width: '100%', 
                            height: '100%', 
                            objectFit: 'cover',
                            cursor: 'pointer'
                          }}
                          onClick={() => handleImageClick(image)}
                        />
                      </div>
                    }
                    actions={[
                      <EyeOutlined 
                        key="view" 
                        onClick={() => handleImageClick(image)}
                      />
                    ]}
                  >
                    <Card.Meta
                      title={
                        <div style={{ 
                          display: 'flex', 
                          justifyContent: 'space-between', 
                          alignItems: 'center' 
                        }}>
                          <span style={{ fontSize: '14px' }}>
                            {image.caption?.substring(0, 20)}...
                          </span>
                          <Tag 
                            color={getImageTypeColor(image.image_type)}
                            size="small"
                          >
                            {getImageTypeLabel(image.image_type)}
                          </Tag>
                        </div>
                      }
                      description={
                        <div>
                          <div style={{ fontSize: '12px', color: '#666' }}>
                            {image.filename} | 페이지 {image.page_number}
                          </div>
                          {image.ocr_text && (
                            <div style={{ 
                              marginTop: '8px', 
                              fontSize: '11px', 
                              color: '#999',
                              maxHeight: '40px',
                              overflow: 'hidden',
                              lineHeight: '1.2'
                            }}>
                              {image.ocr_text.substring(0, 60)}...
                            </div>
                          )}
                        </div>
                      }
                    />
                  </Card>
                </Col>
              ))}
            </Row>
          )}
        </Card>
      </Space>

      {/* 이미지 모달 */}
      <Modal
        title={imageModal.image?.caption || '이미지'}
        open={imageModal.visible}
        onCancel={() => setImageModal({ visible: false, image: null })}
        footer={null}
        width={800}
      >
        {imageModal.image && (
          <div>
            <img
              src={imageModal.image.base64_data}
              alt={imageModal.image.caption}
              style={{ width: '100%', height: 'auto', marginBottom: '16px' }}
            />
            
            <Space direction="vertical" style={{ width: '100%' }}>
              <div>
                <Text strong>파일명: </Text>
                <Text>{imageModal.image.filename}</Text>
              </div>
              
              <div>
                <Text strong>페이지: </Text>
                <Text>{imageModal.image.page_number}</Text>
              </div>
              
              <div>
                <Text strong>타입: </Text>
                <Tag color={getImageTypeColor(imageModal.image.image_type)}>
                  {getImageTypeLabel(imageModal.image.image_type)}
                </Tag>
              </div>
              
              <div>
                <Text strong>크기: </Text>
                <Text>{imageModal.image.image_size?.[0]} × {imageModal.image.image_size?.[1]}</Text>
              </div>
              
              {imageModal.image.ocr_text && (
                <div>
                  <Text strong>OCR 텍스트:</Text>
                  <div style={{ 
                    marginTop: '8px', 
                    padding: '8px', 
                    background: '#f5f5f5', 
                    borderRadius: '4px',
                    fontSize: '12px',
                    lineHeight: '1.4'
                  }}>
                    {imageModal.image.ocr_text}
                  </div>
                </div>
              )}
            </Space>
          </div>
        )}
      </Modal>
    </div>
  );
};

export default ImageGallery; 