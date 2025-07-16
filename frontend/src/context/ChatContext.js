import React, { createContext, useContext, useState, useEffect } from 'react';

const ChatContext = createContext();

export const ChatProvider = ({ children }) => {
  const [messages, setMessages] = useState([]);
  const [isLoading, setIsLoading] = useState(false);

  // localStorage에서 메시지 불러오기
  useEffect(() => {
    const loadMessages = () => {
      try {
        const savedMessages = localStorage.getItem('qa_messages');
        if (savedMessages) {
          const parsedMessages = JSON.parse(savedMessages);
          if (Array.isArray(parsedMessages)) {
            setMessages(parsedMessages);
          }
        }
      } catch (error) {
        console.error('메시지 불러오기 실패:', error);
      }
    };

    loadMessages();
  }, []);

  // 메시지 변경 시 localStorage에 저장
  useEffect(() => {
    const saveMessages = () => {
      try {
        localStorage.setItem('qa_messages', JSON.stringify(messages));
      } catch (error) {
        console.error('메시지 저장 실패:', error);
      }
    };

    if (messages.length > 0) {
      saveMessages();
    }
  }, [messages]);

  // 페이지 언마운트 시 메시지 저장
  useEffect(() => {
    const handleBeforeUnload = () => {
      try {
        localStorage.setItem('qa_messages', JSON.stringify(messages));
      } catch (error) {
        console.error('종료 시 메시지 저장 실패:', error);
      }
    };

    window.addEventListener('beforeunload', handleBeforeUnload);
    return () => {
      window.removeEventListener('beforeunload', handleBeforeUnload);
    };
  }, [messages]);

  const addMessage = (message) => {
    setMessages(prev => [...prev, message]);
  };

  const updateLastMessage = (updatedMessage) => {
    setMessages(prev => {
      const newMessages = [...prev];
      if (newMessages.length > 0) {
        newMessages[newMessages.length - 1] = updatedMessage;
      }
      return newMessages;
    });
  };

  const clearMessages = () => {
    setMessages([]);
    try {
      localStorage.removeItem('qa_messages');
    } catch (error) {
      console.error('메시지 삭제 실패:', error);
    }
  };

  const value = {
    messages,
    isLoading,
    setIsLoading,
    addMessage,
    updateLastMessage,
    clearMessages
  };

  return (
    <ChatContext.Provider value={value}>
      {children}
    </ChatContext.Provider>
  );
};

export const useChat = () => {
  const context = useContext(ChatContext);
  if (!context) {
    throw new Error('useChat must be used within a ChatProvider');
  }
  return context;
}; 