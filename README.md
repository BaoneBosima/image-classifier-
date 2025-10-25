# 🤖 AI Image Classifier Web App

An advanced AI-powered image classification web application with explainability, multiple models, and real-time processing.

## ✨ Features

### 🌟 Core Features
- **Multi-Model Classification** - ResNet50, MobileNetV2, EfficientNet
- **Real-time Processing** - Fast image classification with live updates
- **Grad-CAM Visualization** - Explainable AI with heat map overlays
- **Model Comparison** - Compare predictions across different models
- **Batch Processing** - Process multiple images simultaneously
- **Image Quality Analysis** - Comprehensive image metrics
- **Custom Domains** - Focus on specific categories (animals, vehicles, food, objects)
- **Responsive Design** - Works perfectly on all devices
- **Dark/Light Theme** - Toggle between themes

### 🤖 AI Features
- **Advanced Models** - State-of-the-art deep learning models
- **Explainability** - Grad-CAM heat maps show model attention
- **Confidence Scoring** - Detailed confidence levels for predictions
- **Quality Metrics** - Brightness, contrast, sharpness analysis
- **Custom Training** - Support for custom model training
- **Model Ensemble** - Combine multiple models for better accuracy

### 🎨 UI/UX Features
- **Drag & Drop Upload** - Intuitive image upload interface
- **Real-time Updates** - Live processing status via WebSocket
- **Interactive Charts** - Beautiful confidence score visualizations
- **Smooth Animations** - Powered by Framer Motion
- **Toast Notifications** - Beautiful notification system
- **Loading States** - Engaging loading animations
- **Error Handling** - Comprehensive error management

## 🚀 Quick Start

### Prerequisites
- Node.js (v16 or higher)
- Python (v3.8 or higher)
- PyTorch (v2.0 or higher)

### Installation

1. **Clone and setup the project:**
```bash
cd image-classifier
npm run install-all
```

2. **Configure environment variables:**
```bash
cp env.example .env
# Edit .env with your configuration
```

3. **Start the services:**
```bash
# Start all services
npm run dev

# Or start individually:
npm run server    # Backend server
npm run client    # React frontend
cd ai-service && python main.py  # AI service
```

4. **Open your browser:**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:5000
   - AI Service: http://localhost:8000

## 🏗️ Architecture

```
image-classifier/
├── client/                 # React frontend
│   ├── src/
│   │   ├── App.tsx        # Main app component
│   │   └── App.css        # Styles
│   └── package.json
├── ai-service/            # Python AI service
│   ├── main.py           # FastAPI AI service
│   ├── requirements.txt
│   └── imagenet_classes.json
├── server.js             # Node.js backend
├── package.json
└── README.md
```

## 🔧 Tech Stack

### Frontend
- **React 18** - Modern React with hooks
- **TypeScript** - Type-safe development
- **Framer Motion** - Smooth animations
- **Chart.js** - Data visualization
- **React Dropzone** - File uploads
- **Lucide React** - Beautiful icons
- **React Hot Toast** - Notifications

### Backend
- **Node.js** - JavaScript runtime
- **Express** - Web framework
- **Socket.io** - Real-time communication
- **Multer** - File uploads
- **Sharp** - Image processing

### AI Service
- **FastAPI** - Modern Python web framework
- **PyTorch** - Deep learning framework
- **Torchvision** - Computer vision models
- **OpenCV** - Image processing
- **PIL** - Image manipulation
- **NumPy** - Numerical computing

## 🌐 API Endpoints

### Backend API (Port 5000)
- `GET /` - API information
- `GET /health` - Health check
- `GET /models` - Available models
- `POST /classify` - Classify single image
- `POST /compare` - Compare models
- `POST /batch` - Batch processing

### AI Service API (Port 8000)
- `POST /predict` - Single image prediction
- `POST /predict/batch` - Batch predictions
- `POST /compare/models` - Model comparison
- `GET /models` - Model information
- `GET /domains` - Custom domains
- `GET /health` - Health check

## 🎯 Usage Examples

### Single Image Classification
```typescript
const formData = new FormData();
formData.append('file', imageFile);
formData.append('model_name', 'resnet50');
formData.append('include_gradcam', 'true');

const response = await fetch('/classify', {
  method: 'POST',
  body: formData
});

const result = await response.json();
```

### Model Comparison
```typescript
const formData = new FormData();
formData.append('file', imageFile);
formData.append('models', JSON.stringify(['resnet50', 'mobilenet']));

const response = await fetch('/compare', {
  method: 'POST',
  body: formData
});

const comparison = await response.json();
```

### Batch Processing
```typescript
const formData = new FormData();
imageFiles.forEach(file => formData.append('images', file));
formData.append('model_name', 'resnet50');

const response = await fetch('/batch', {
  method: 'POST',
  body: formData
});

const batchResults = await response.json();
```

## 🚀 Deployment

### Frontend (Vercel)
```bash
cd client
npm run build
# Deploy to Vercel
```

### Backend (Render/Railway)
```bash
# Deploy server.js to your preferred platform
```

### AI Service (Docker)
```bash
cd ai-service
docker build -t ai-classifier .
docker run -p 8000:8000 ai-classifier
```

## 🔮 Future Enhancements

- [ ] **Custom Model Training** - Train models on custom datasets
- [ ] **Object Detection** - Bounding box detection
- [ ] **Image Segmentation** - Pixel-level classification
- [ ] **Style Transfer** - Neural style transfer
- [ ] **Image Generation** - GAN-based image generation
- [ ] **Mobile App** - React Native version
- [ ] **Cloud Integration** - AWS/Azure deployment
- [ ] **API Rate Limiting** - Production-ready API

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the amazing deep learning framework
- FastAPI for the modern Python web framework
- React community for amazing tools
- Computer vision researchers for the models

---

**Made with ❤️ and AI** 🤖


