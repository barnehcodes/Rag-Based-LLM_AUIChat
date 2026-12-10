import { useState, useRef, useEffect } from 'react';
import { 
  Box, 
  Card, 
  TextField, 
  Button, 
  Typography, 
  Paper, 
  Avatar, 
  Chip,
  Stack,
  useTheme,
  Container,
  CircularProgress,
  Alert,
  Snackbar
} from '@mui/material';
import { Send as SendIcon, SmartToy as BotIcon, Person as PersonIcon, Warning as WarningIcon, Description as SourceIcon } from '@mui/icons-material';
import { animate, createScope } from 'animejs';

const API_URL = import.meta.env.VITE_API_URL;

const OFFLINE_MESSAGE =
  "The assistant's backend is offline right now (it runs on a self-hosted server). Please try again later.";

// Gemini answers use **bold** markdown; render it as plain text.
const stripMarkdown = (text) => text.replace(/\*\*(.+?)\*\*/g, '$1');

const ChatMessage = ({ message, isUser, mode, sources = [] }) => {
  const theme = useTheme();
  const messageRef = useRef(null);
  const animScope = useRef(null);

  useEffect(() => {
    if (!messageRef.current) return;
    
    animScope.current = createScope({ root: messageRef }).add(() => {
      animate(messageRef.current, {
        opacity: [0, 1],
        translateY: [20, 0],
        duration: 400,
        easing: 'easeOutQuad'
      });
    });
    
    return () => {
      if (animScope.current) animScope.current.revert();
    };
  }, []);

  const isFallback = !isUser && mode === 'error';

  return (
    <Box
      ref={messageRef}
      sx={{
        display: 'flex',
        flexDirection: isUser ? 'row-reverse' : 'row',
        mb: 2,
        opacity: 0,
      }}
    >
      <Avatar
        sx={{
          bgcolor: isUser ? 'primary.main' : isFallback ? 'warning.main' : 'secondary.main',
          mr: isUser ? 0 : 1,
          ml: isUser ? 1 : 0,
        }}
      >
        {isUser ? <PersonIcon /> : isFallback ? <WarningIcon /> : <BotIcon />}
      </Avatar>
      <Paper
        elevation={1}
        sx={{
          p: 2,
          maxWidth: '75%',
          borderRadius: 2,
          backgroundColor: isUser ? 'primary.light' : 
                          isFallback ? theme.palette.mode === 'dark' ? 'warning.dark' : 'warning.light' : 
                          theme.palette.mode === 'dark' ? 'grey.800' : 'grey.100',
          color: isUser ? 'primary.contrastText' : 'text.primary',
          position: 'relative',
          '&:after': isUser ? {
            content: '""',
            position: 'absolute',
            right: '-10px',
            top: '50%',
            transform: 'translateY(-50%)',
            borderTop: '10px solid transparent',
            borderBottom: '10px solid transparent',
            borderLeft: `10px solid ${theme.palette.primary.light}`,
          } : {
            content: '""',
            position: 'absolute',
            left: '-10px',
            top: '50%',
            transform: 'translateY(-50%)',
            borderTop: '10px solid transparent',
            borderBottom: '10px solid transparent',
            borderRight: `10px solid ${isFallback ? 
              (theme.palette.mode === 'dark' ? theme.palette.warning.dark : theme.palette.warning.light) : 
              (theme.palette.mode === 'dark' ? theme.palette.grey[800] : theme.palette.grey[100])}`,
          },
        }}
      >
        <Typography variant="body1" sx={{ whiteSpace: 'pre-wrap' }}>
          {isUser ? message : stripMarkdown(message)}
        </Typography>
        {sources.length > 0 && (
          <Stack direction="row" sx={{ mt: 1.5, flexWrap: 'wrap', gap: 0.5 }}>
            {sources.map((src, i) => (
              <Chip
                key={i}
                size="small"
                variant="outlined"
                icon={<SourceIcon />}
                label={`[${i + 1}] ${src.source}, p. ${src.page}`}
                title={src.text}
              />
            ))}
          </Stack>
        )}
      </Paper>
    </Box>
  );
};

const ChatMetrics = ({ responseTime }) => {
  if (!responseTime) return null;
  return (
    <Box sx={{ display: 'flex', justifyContent: 'center', mt: 2 }}>
      <Chip label={`Last response: ${responseTime.toFixed(1)} s`} variant="outlined" />
    </Box>
  );
};

const ChatInterface = () => {
  const [messages, setMessages] = useState([
    { text: "Hello! I'm AUIChat. How can I assist you with Al Akhawayn University information today?", isUser: false, mode: 'rag' },
  ]);
  const [inputValue, setInputValue] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [responseTime, setResponseTime] = useState(0);
  const [dbOffline, setDbOffline] = useState(false);
  const [snackbarOpen, setSnackbarOpen] = useState(false);
  
  const messagesEndRef = useRef(null);
  const chatContainerRef = useRef(null);
  const animScope = useRef(null);
  const theme = useTheme();
  
  // // Scroll to bottom of messages
  // useEffect(() => {
  //   if (messagesEndRef.current) {
  //     messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
  //   }
  // }, [messages]);
  
  // Animation for the chat container on mount
  useEffect(() => {
    if (!chatContainerRef.current) return;
    
    animScope.current = createScope({ root: chatContainerRef }).add(() => {
      animate('.chat-container', {
        translateY: [50, 0],
        opacity: [0, 1],
        duration: 800,
        easing: 'easeOutQuad'
      });
    });

    return () => {
      if (animScope.current) animScope.current.revert();
    };
  }, []);

  // Check API health on mount; the backend is self-hosted and may be offline
  useEffect(() => {
    const checkApiHealth = async () => {
      try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        const healthy = data.qdrant === 'ok';
        setDbOffline(!healthy);
        setSnackbarOpen(!healthy);
      } catch (error) {
        console.error('Error checking API health:', error);
        setDbOffline(true);
        setSnackbarOpen(true);
      }
    };
    checkApiHealth();
  }, []);

  // Suggested queries
  const suggestedQueries = [
    "What are the requirements for the PiP program?",
    "What counseling services are available at AUI?",
    "How do I apply for undergraduate admission?",
    "What is the transfer student process?",
    "What GPA do I need to avoid academic probation?"
  ];
  
  const handleSendMessage = async () => {
    if (inputValue.trim() === '') return;
    
    // Add user message
    setMessages(prev => [...prev, { text: inputValue, isUser: true }]);
    const userQuery = inputValue;
    setInputValue('');
    setIsLoading(true);
    
    const startedAt = performance.now();
    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: userQuery }),
      });
      const data = await response.json();

      if (!response.ok) {
        // 429 (rate limit) and 503 (LLM busy) come with a readable `detail`
        const detail = typeof data.detail === 'string' ? data.detail : 'Something went wrong, please try again.';
        setMessages(prev => [...prev, { text: detail, isUser: false, mode: 'error' }]);
        return;
      }

      setDbOffline(false);
      setMessages(prev => [...prev, { text: data.answer, isUser: false, mode: 'rag', sources: data.sources }]);
    } catch (error) {
      console.error('Error calling RAG API:', error);
      setDbOffline(true);
      setMessages(prev => [...prev, { text: OFFLINE_MESSAGE, isUser: false, mode: 'error' }]);
    } finally {
      setResponseTime((performance.now() - startedAt) / 1000);
      setIsLoading(false);
    }
  };

  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const handleSuggestedQuery = (query) => {
    setInputValue(query);
    // Focus on the input field
    document.querySelector('textarea').focus();
  };
  
  const handleCloseSnackbar = () => {
    setSnackbarOpen(false);
  };
  
  return (
    <Container ref={chatContainerRef} maxWidth="md" sx={{ mb: 8, position: 'relative' }}>
      {/* Connection status notification */}
      <Snackbar
        open={snackbarOpen}
        autoHideDuration={8000}
        onClose={handleCloseSnackbar}
        anchorOrigin={{ vertical: 'top', horizontal: 'center' }}
      >
        <Alert 
          onClose={handleCloseSnackbar} 
          severity="warning" 
          sx={{ width: '100%' }}
        >
          {OFFLINE_MESSAGE}
        </Alert>
      </Snackbar>
      
      <Card 
        className="chat-container"
        elevation={4} 
        sx={{
          borderRadius: 3,
          overflow: 'hidden',
          backgroundColor: theme.palette.mode === 'dark' ? 'rgba(30, 30, 50, 0.7)' : 'rgba(255, 255, 255, 0.85)',
          backdropFilter: 'blur(8px)',
          transition: 'all 0.3s ease',
          position: 'relative',
          zIndex: 10, // Higher z-index to ensure chat appears above all other elements
          '&:hover': {
            boxShadow: theme.shadows[8],
          },
        }}
      >
        <Box 
          sx={{ 
            p: 2, 
            bgcolor: 'primary.main', 
            color: 'primary.contrastText',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center'
          }}
        >
          <Typography variant="h6">AUIChat Assistant</Typography>
          {dbOffline && (
            <Chip 
              size="small"
              label="Offline" 
              color="warning" 
              icon={<WarningIcon />}
            />
          )}
        </Box>
        
        <ChatMetrics responseTime={responseTime} />

        {/* Suggested queries */}
        <Box sx={{ p: 2, display: 'flex', flexWrap: 'wrap', gap: 1 }}>
          {suggestedQueries.map((query, index) => (
            <Chip
              key={index}
              label={query}
              variant="outlined"
              onClick={() => handleSuggestedQuery(query)}
              sx={{ 
                cursor: 'pointer',
                '&:hover': { bgcolor: 'primary.light', color: 'primary.contrastText' }
              }}
            />
          ))}
        </Box>
        
        <Box 
          sx={{ 
            height: '350px', 
            overflowY: 'auto', 
            p: 2,
            display: 'flex',
            flexDirection: 'column',
          }}
        >
          {messages.map((message, index) => (
            <ChatMessage 
              key={index} 
              message={message.text} 
              isUser={message.isUser} 
              mode={message.mode}
              sources={message.sources}
            />
          ))}
          <div ref={messagesEndRef} />
        </Box>
        
        <Box 
          sx={{ 
            p: 2, 
            borderTop: 1, 
            borderColor: 'divider',
            display: 'flex',
            alignItems: 'flex-end', 
          }}
        >
          <TextField
            fullWidth
            multiline
            maxRows={4}
            placeholder="Type your message here..."
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleKeyPress}
            variant="outlined"
            sx={{ mr: 1 }}
            disabled={isLoading}
          />
          <Button 
            variant="contained" 
            color="primary" 
            endIcon={isLoading ? <CircularProgress size={20} color="inherit" /> : <SendIcon />}
            onClick={handleSendMessage}
            disabled={inputValue.trim() === '' || isLoading}
            sx={{ 
              height: 56,
              borderRadius: 2,
              px: 3, 
              transition: 'all 0.2s ease',
              '&:hover': {
                transform: 'translateY(-2px)',
              }
            }}
          >
            {isLoading ? 'Thinking...' : 'Send'}
          </Button>
        </Box>
      </Card>
    </Container>
  );
};

export default ChatInterface;