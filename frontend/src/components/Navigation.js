import React, { useState } from 'react';
import { Layout, Menu, Typography, Drawer, Avatar, Button } from 'antd';
import { 
  UploadOutlined, 
  QuestionCircleOutlined, 
  MonitorOutlined, 
  PictureOutlined,
  SettingOutlined,
  MenuOutlined,
  FileTextOutlined,
  MenuFoldOutlined,
  MenuUnfoldOutlined
} from '@ant-design/icons';

const { Sider } = Layout;
const { Title, Text } = Typography;

const Navigation = ({ currentPage, onPageChange, onCollapse }) => {
  const [collapsed, setCollapsed] = useState(false);
  const [drawerVisible, setDrawerVisible] = useState(false);
  const [isMobile, setIsMobile] = useState(window.innerWidth <= 768);

  // 화면 크기 변화 감지
  React.useEffect(() => {
    const handleResize = () => {
      const mobile = window.innerWidth <= 768;
      setIsMobile(mobile);
      if (!mobile) {
        setDrawerVisible(false);
      }
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const handleCollapse = (collapsed) => {
    setCollapsed(collapsed);
    if (onCollapse) {
      onCollapse(collapsed);
    }
  };

  const toggleCollapse = () => {
    handleCollapse(!collapsed);
  };

  const menuItems = [
    {
      key: 'monitoring',
      icon: <MonitorOutlined style={{ fontSize: '16px', color: '#fa8c16' }} />,
      label: <span style={{ color: '#333', fontWeight: '500', textAlign: 'left' }}>모니터링</span>,
      style: { textAlign: 'left' }
    },
    {
      key: 'upload',
      icon: <UploadOutlined style={{ fontSize: '16px', color: '#1890ff' }} />,
      label: <span style={{ color: '#333', fontWeight: '500', textAlign: 'left' }}>파일 업로드</span>,
      style: { textAlign: 'left' }
    },
    {
      key: 'qa',
      icon: <QuestionCircleOutlined style={{ fontSize: '16px', color: '#52c41a' }} />,
      label: <span style={{ color: '#333', fontWeight: '500', textAlign: 'left' }}>질의응답</span>,
      style: { textAlign: 'left' }
    },
    {
      key: 'embedding-strategy',
      icon: <SettingOutlined style={{ fontSize: '16px', color: '#722ed1' }} />,
      label: <span style={{ color: '#333', fontWeight: '500', textAlign: 'left' }}>임베딩 전략 관리</span>,
      style: { textAlign: 'left' }
    },
    {
      key: 'images',
      icon: <PictureOutlined style={{ fontSize: '16px', color: '#eb2f96' }} />,
      label: <span style={{ color: '#333', fontWeight: '500', textAlign: 'left' }}>이미지 갤러리</span>,
      style: { textAlign: 'left' }
    },
  ];

  const handleMenuClick = (e) => {
    onPageChange(e.key);
    if (isMobile) {
      setDrawerVisible(false);
    }
  };

  if (isMobile) {
    return (
      <>
        <div
          style={{
            position: 'fixed',
            top: 0,
            left: 0,
            right: 0,
            height: '64px',
            background: '#fff',
            zIndex: 1000,
            display: 'flex',
            alignItems: 'center',
            padding: '0 16px',
            boxShadow: '0 2px 8px rgba(0, 0, 0, 0.15)'
          }}
        >
          <MenuOutlined
            style={{ 
              fontSize: '20px', 
              color: '#1890ff', 
              cursor: 'pointer' 
            }}
            onClick={() => setDrawerVisible(true)}
          />
          <div style={{ display: 'flex', alignItems: 'center', marginLeft: '12px' }}>
            <Avatar 
              icon={<FileTextOutlined />} 
              style={{ 
                backgroundColor: '#1890ff',
                marginRight: '8px'
              }} 
              size="small"
            />
            <Title 
              level={4} 
              style={{ 
                margin: 0, 
                color: '#1890ff',
                fontWeight: '600'
              }}
            >
              PDF QA
            </Title>
          </div>
        </div>
        <Drawer
          title={
            <div style={{ display: 'flex', alignItems: 'center' }}>
              <Avatar 
                icon={<FileTextOutlined />} 
                style={{ 
                  backgroundColor: '#1890ff',
                  marginRight: '8px'
                }} 
                size="small"
              />
              <span style={{ color: '#1890ff', fontWeight: '600' }}>PDF QA</span>
            </div>
          }
          placement="left"
          onClose={() => setDrawerVisible(false)}
          open={drawerVisible}
          width={280}
          bodyStyle={{ padding: '16px 0' }}
        >
          <Menu
            mode="vertical"
            selectedKeys={[currentPage]}
            onClick={handleMenuClick}
            items={menuItems}
            style={{
              border: 'none',
              background: 'transparent',
              textAlign: 'left'
            }}
            className="left-aligned-menu"
          />
        </Drawer>
      </>
    );
  }

  return (
    <Sider
      collapsible
      collapsed={collapsed}
      onCollapse={handleCollapse}
      width={280}
      collapsedWidth={80}
      trigger={null}
      style={{
        overflow: 'auto',
        height: '100vh',
        position: 'fixed',
        left: 0,
        top: 0,
        bottom: 0,
        background: '#fff',
        boxShadow: '2px 0 8px rgba(0, 0, 0, 0.15)',
        zIndex: 100
      }}
    >
      <div
        style={{
          height: '80px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: collapsed ? '0 16px' : '0 24px',
          borderBottom: '1px solid #f0f0f0',
          marginBottom: '16px'
        }}
      >
        <div style={{ 
          display: 'flex', 
          alignItems: 'center',
          flex: 1,
          justifyContent: collapsed ? 'center' : 'flex-start'
        }}>
          {collapsed ? (
            <Avatar 
              icon={<FileTextOutlined />} 
              style={{ 
                backgroundColor: '#1890ff'
              }} 
              size="large"
            />
          ) : (
            <div style={{ display: 'flex', alignItems: 'center' }}>
              <Avatar 
                icon={<FileTextOutlined />} 
                style={{ 
                  backgroundColor: '#1890ff',
                  marginRight: '12px'
                }} 
                size="large"
              />
              <div>
                <Title
                  level={3}
                  style={{
                    color: '#1890ff',
                    margin: 0,
                    fontWeight: '600',
                    fontSize: '20px'
                  }}
                >
                  PDF QA
                </Title>
                <Text style={{ color: '#666', fontSize: '12px' }}>
                  문서 질의응답 시스템
                </Text>
              </div>
            </div>
          )}
        </div>
        
        <Button
          type="text"
          icon={collapsed ? <MenuUnfoldOutlined /> : <MenuFoldOutlined />}
          onClick={toggleCollapse}
          style={{
            fontSize: '16px',
            width: '32px',
            height: '32px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#666',
            marginLeft: collapsed ? '0' : '8px'
          }}
        />
      </div>
      
      <Menu
        mode="inline"
        selectedKeys={[currentPage]}
        onClick={handleMenuClick}
        items={menuItems}
        style={{
          border: 'none',
          background: 'transparent',
          fontSize: '14px',
          textAlign: 'left'
        }}
        inlineIndent={collapsed ? 0 : 16}
        className="left-aligned-menu"
      />
      
      {!collapsed && (
        <div style={{ 
          position: 'absolute', 
          bottom: '24px', 
          left: '24px', 
          right: '24px',
          padding: '16px',
          background: '#f8f9fa',
          borderRadius: '8px',
          textAlign: 'center'
        }}>
          <Text style={{ color: '#666', fontSize: '12px' }}>
            Multi-Agent PDF QA System
          </Text>
        </div>
      )}
    </Sider>
  );
};

export default Navigation; 