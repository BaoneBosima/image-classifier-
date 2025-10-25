// Import required dependencies for the AI image classifier backend
const express = require('express');           // Web framework for Node.js
const cors = require('cors');                 // Cross-Origin Resource Sharing middleware
const multer = require('multer');             // Middleware for handling multipart/form-data (file uploads)
const sharp = require('sharp');               // High-performance image processing library
const axios = require('axios');               // HTTP client for making requests to AI service
const { Server } = require('socket.io');      // Real-time bidirectional event-based communication
const http = require('http');                 // HTTP server module
require('dotenv').config();                   // Load environment variables from .env file

// Initialize Express application and HTTP server
const app = express();
const server = http.createServer(app);

// Configure Socket.IO for real-time communication with CORS settings
const io = new Server(server, {
  cors: {
    origin: "http://localhost:3000",  // Allow connections from React frontend
    methods: ["GET", "POST"]          // Allowed HTTP methods
  }
});

// Configure middleware for the Express application
app.use(cors());                    // Enable CORS for all routes
app.use(express.json());           // Parse JSON request bodies
app.use(express.static('uploads')); // Serve static files from uploads directory

// Configure file upload middleware using Multer
const storage = multer.memoryStorage();  // Store files in memory for processing
const upload = multer({ 
  storage: storage,
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB file size limit
  fileFilter: (req, file, cb) => {
    // Only allow image files to be uploaded
    if (file.mimetype.startsWith('image/')) {
      cb(null, true);
    } else {
      cb(new Error('Only image files are allowed'), false);
    }
  }
});

// AI Service URL configuration - points to the Python FastAPI service
const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';

// ============================================================================
// API ROUTES - Define all HTTP endpoints for the image classifier
// ============================================================================

// GET / - API information and status endpoint
app.get('/', (req, res) => {
  res.json({
    message: '🤖 AI Image Classifier API',
    version: '1.0.0',
    status: 'active',
    features: [
      'Image Classification',
      'Grad-CAM Visualization',
      'Model Comparison',
      'Batch Processing',
      'Image Quality Analysis'
    ]
  });
});

// GET /health - Health check endpoint that verifies AI service connectivity
app.get('/health', async (req, res) => {
  try {
    // Check AI service health by making a request to the Python service
    const aiHealth = await axios.get(`${AI_SERVICE_URL}/health`);
    
    res.json({
      status: 'healthy',
      ai_service: aiHealth.data,
      timestamp: new Date().toISOString()
    });
  } catch (error) {
    res.status(500).json({
      status: 'unhealthy',
      error: 'AI service unavailable',
      timestamp: new Date().toISOString()
    });
  }
});

// GET /models - Retrieve available AI models from the Python service
app.get('/models', async (req, res) => {
  try {
    const response = await axios.get(`${AI_SERVICE_URL}/models`);
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: 'Failed to fetch models' });
  }
});

// POST /classify - Main image classification endpoint
app.post('/classify', upload.single('image'), async (req, res) => {
  try {
    // Validate that an image file was uploaded
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided' });
    }

    // Process image with Sharp for optimization
    const processedImage = await sharp(req.file.buffer)
      .resize(800, 600, { fit: 'inside' })  // Resize while maintaining aspect ratio
      .jpeg({ quality: 90 })                 // Convert to JPEG with high quality
      .toBuffer();                          // Convert to buffer for transmission

    // Prepare form data for AI service request
    const formData = new FormData();
    formData.append('file', new Blob([processedImage]), req.file.originalname);
    formData.append('model_name', req.body.model_name || 'resnet50');
    formData.append('include_gradcam', req.body.include_gradcam || 'false');
    if (req.body.custom_domain) {
      formData.append('custom_domain', req.body.custom_domain);
    }

    // Forward request to Python AI service
    const response = await axios.post(`${AI_SERVICE_URL}/predict`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    });

    // Emit real-time update via WebSocket
    io.emit('classificationComplete', {
      filename: req.file.originalname,
      result: response.data
    });

    // Return classification results to client
    res.json(response.data);
  } catch (error) {
    console.error('Classification error:', error);
    res.status(500).json({ 
      error: 'Classification failed',
      details: error.message 
    });
  }
});

app.post('/compare', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided' });
    }

    // Process image with Sharp
    const processedImage = await sharp(req.file.buffer)
      .resize(800, 600, { fit: 'inside' })
      .jpeg({ quality: 90 })
      .toBuffer();

    // Forward to AI service
    const formData = new FormData();
    formData.append('file', new Blob([processedImage]), req.file.originalname);
    formData.append('models', JSON.stringify(['resnet50', 'mobilenet', 'efficientnet']));

    const response = await axios.post(`${AI_SERVICE_URL}/compare/models`, formData, {
      headers: {
        'Content-Type': 'multipart/form-data'
      }
    });

    // Emit real-time update
    io.emit('comparisonComplete', {
      filename: req.file.originalname,
      result: response.data
    });

    res.json(response.data);
  } catch (error) {
    console.error('Comparison error:', error);
    res.status(500).json({ 
      error: 'Model comparison failed',
      details: error.message 
    });
  }
});

app.post('/batch', upload.array('images', 10), async (req, res) => {
  try {
    if (!req.files || req.files.length === 0) {
      return res.status(400).json({ error: 'No image files provided' });
    }

    const results = [];
    
    for (const file of req.files) {
      try {
        // Process image with Sharp
        const processedImage = await sharp(file.buffer)
          .resize(800, 600, { fit: 'inside' })
          .jpeg({ quality: 90 })
          .toBuffer();

        // Forward to AI service
        const formData = new FormData();
        formData.append('file', new Blob([processedImage]), file.originalname);
        formData.append('model_name', req.body.model_name || 'resnet50');
        formData.append('include_gradcam', req.body.include_gradcam || 'false');

        const response = await axios.post(`${AI_SERVICE_URL}/predict`, formData, {
          headers: {
            'Content-Type': 'multipart/form-data'
          }
        });

        results.push({
          filename: file.originalname,
          success: true,
          result: response.data
        });
      } catch (error) {
        results.push({
          filename: file.originalname,
          success: false,
          error: error.message
        });
      }
    }

    // Emit real-time update
    io.emit('batchComplete', {
      totalFiles: req.files.length,
      results: results
    });

    res.json({
      success: true,
      totalFiles: req.files.length,
      successfulClassifications: results.filter(r => r.success).length,
      results: results
    });
  } catch (error) {
    console.error('Batch processing error:', error);
    res.status(500).json({ 
      error: 'Batch processing failed',
      details: error.message 
    });
  }
});

// Socket.IO for real-time updates
io.on('connection', (socket) => {
  console.log('Client connected:', socket.id);
  
  socket.on('disconnect', () => {
    console.log('Client disconnected:', socket.id);
  });
});

const PORT = process.env.PORT || 5000;
server.listen(PORT, () => {
  console.log(`🤖 AI Image Classifier Server running on port ${PORT}`);
  console.log(`🔗 AI Service URL: ${AI_SERVICE_URL}`);
  console.log(`📡 Real-time Updates: ENABLED`);
});


