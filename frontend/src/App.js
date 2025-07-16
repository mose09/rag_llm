import React, { useState } from 'react';
import { Layout } from 'antd';
import Navigation from './components/Navigation';
import FileUpload from './pages/FileUpload';
import QAPage from './pages/QAPage';
import Monitoring from './pages/Monitoring';
import ImageGallery from './pages/ImageGallery';
import EmbeddingStrategy from './pages/EmbeddingStrategy';
import { ChatProvider } from './context/ChatContext';
import axios from 'axios';
import './App.css';

const { Content } = Layout;

// axios 기본 URL 설정
axios.defaults.baseURL = 'http://localhost:8000';

function App() {
  const [currentPage, setCurrentPage] = useState('monitoring');
  const [isMobile, setIsMobile] = useState(window.innerWidth <= 768);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  React.useEffect(() => {
    const handleResize = () => {
      setIsMobile(window.innerWidth <= 768);
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, []);

  const handleSidebarCollapse = (collapsed) => {
    setSidebarCollapsed(collapsed);
  };

  const getContentMarginLeft = () => {
    if (isMobile) return 0;
    return sidebarCollapsed ? 80 : 280;
  };

  const renderPage = () => {
    switch (currentPage) {
      case 'monitoring':
        return <Monitoring />;
      case 'upload':
        return <FileUpload />;
      case 'qa':
        return <QAPage />;
      case 'embedding-strategy':
        return <EmbeddingStrategy />;
      case 'images':
        return <ImageGallery />;
      default:
        return <Monitoring />;
    }
  };

  return (
    <ChatProvider>
      <div className="App">
        <Layout style={{ minHeight: '100vh' }}>
          <Navigation 
            currentPage={currentPage} 
            onPageChange={setCurrentPage}
            onCollapse={handleSidebarCollapse}
          />
          <Layout style={{ 
            marginLeft: getContentMarginLeft(),
            marginTop: isMobile ? 64 : 0,
            transition: 'margin-left 0.2s'
          }}>
            <Content style={{ 
              margin: 0, 
              background: '#f0f2f5',
              minHeight: isMobile ? 'calc(100vh - 64px)' : '100vh',
              padding: '24px'
            }}>
              {renderPage()}
            </Content>
          </Layout>
        </Layout>
      </div>
    </ChatProvider>
  );
}

export default App; 