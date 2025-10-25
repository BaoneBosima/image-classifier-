import React, { useState, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { motion, AnimatePresence } from 'framer-motion';
import { Toaster, toast } from 'react-hot-toast';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { 
  Upload, 
  Image as ImageIcon, 
  Brain, 
  Eye, 
  Download, 
  RefreshCw,
  Settings,
  Zap,
  Target,
  TrendingUp
} from 'lucide-react';
import './App.css';

interface Prediction {
  class_id: number;
  class_name: string;
  confidence: number;
}

interface PredictionResult {
  model_name: string;
  predictions: Prediction[];
  top_prediction: Prediction;
}

interface ClassificationResult {
  success: boolean;
  prediction: PredictionResult;
  gradcam?: string;
  quality_metrics: {
    brightness: number;
    contrast: number;
    sharpness: number;
    resolution: string;
    aspect_ratio: number;
  };
  processing_time: string;
}

interface AppState {
  selectedImage: File | null;
  imagePreview: string | null;
  classificationResult: ClassificationResult | null;
  loading: boolean;
  error: string | null;
  selectedModel: string;
  includeGradcam: boolean;
  customDomain: string;
  theme: 'light' | 'dark';
}

const App: React.FC = () => {
  const [state, setState] = useState<AppState>({
    selectedImage: null,
    imagePreview: null,
    classificationResult: null,
    loading: false,
    error: null,
    selectedModel: 'resnet50',
    includeGradcam: false,
    customDomain: '',
    theme: 'light'
  });

  const availableModels = ['resnet50', 'mobilenet', 'efficientnet'];
  const customDomains = ['animals', 'vehicles', 'food', 'objects'];

  const onDrop = useCallback((acceptedFiles: File[]) => {
    const file = acceptedFiles[0];
    if (file) {
      setState(prev => ({
        ...prev,
        selectedImage: file,
        imagePreview: URL.createObjectURL(file),
        classificationResult: null,
        error: null
      }));
      
      toast.success('Image uploaded successfully!', {
        icon: '📸',
        duration: 3000,
      });
    }
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png', '.gif', '.bmp', '.webp']
    },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024 // 10MB
  });

  const classifyImage = async () => {
    if (!state.selectedImage) {
      toast.error('Please select an image first!');
      return;
    }

    setState(prev => ({ ...prev, loading: true, error: null }));

    try {
      const formData = new FormData();
      formData.append('file', state.selectedImage);
      formData.append('model_name', state.selectedModel);
      formData.append('include_gradcam', state.includeGradcam.toString());
      if (state.customDomain) {
        formData.append('custom_domain', state.customDomain);
      }

      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const result: ClassificationResult = await response.json();
      
      setState(prev => ({
        ...prev,
        classificationResult: result,
        loading: false
      }));

      toast.success('Image classified successfully!', {
        icon: '🎯',
        duration: 3000,
      });
    } catch (error) {
      console.error('Classification failed:', error);
      setState(prev => ({
        ...prev,
        error: error instanceof Error ? error.message : 'Classification failed',
        loading: false
      }));
      
      toast.error('Classification failed. Please try again.', {
        icon: '❌',
        duration: 4000,
      });
    }
  };

  const compareModels = async () => {
    if (!state.selectedImage) {
      toast.error('Please select an image first!');
      return;
    }

    setState(prev => ({ ...prev, loading: true, error: null }));

    try {
      const formData = new FormData();
      formData.append('file', state.selectedImage);
      formData.append('models', JSON.stringify(availableModels));

      const response = await fetch('http://localhost:8000/compare/models', {
        method: 'POST',
        body: formData
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const result = await response.json();
      
      setState(prev => ({
        ...prev,
        classificationResult: {
          success: true,
          prediction: {
            model_name: 'comparison',
            predictions: result.model_predictions[state.selectedModel]?.predictions || [],
            top_prediction: result.model_predictions[state.selectedModel]?.top_prediction || {}
          },
          quality_metrics: result.quality_metrics,
          processing_time: result.processing_time
        },
        loading: false
      }));

      toast.success('Model comparison completed!', {
        icon: '📊',
        duration: 3000,
      });
    } catch (error) {
      console.error('Model comparison failed:', error);
      setState(prev => ({
        ...prev,
        error: error instanceof Error ? error.message : 'Model comparison failed',
        loading: false
      }));
      
      toast.error('Model comparison failed. Please try again.', {
        icon: '❌',
        duration: 4000,
      });
    }
  };

  const toggleTheme = () => {
    setState(prev => ({
      ...prev,
      theme: prev.theme === 'light' ? 'dark' : 'light'
    }));
  };

  const resetApp = () => {
    setState(prev => ({
      ...prev,
      selectedImage: null,
      imagePreview: null,
      classificationResult: null,
      error: null
    }));
    
    toast.success('App reset successfully!', {
      icon: '🔄',
      duration: 2000,
    });
  };

  return (
    <div className={`app ${state.theme}`}>
      <Toaster 
        position="top-right"
        toastOptions={{
          style: {
            background: state.theme === 'dark' ? '#1a1a1a' : '#fff',
            color: state.theme === 'dark' ? '#fff' : '#000',
            border: `1px solid ${state.theme === 'dark' ? '#333' : '#e0e0e0'}`,
          },
        }}
      />

      <motion.header 
        className="app-header"
        initial={{ opacity: 0, y: -50 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8 }}
      >
        <div className="header-content">
          <motion.h1 
            className="app-title"
            whileHover={{ scale: 1.05 }}
            transition={{ type: "spring", stiffness: 300 }}
          >
            🤖 AI Image Classifier
          </motion.h1>
          <p className="app-subtitle">Advanced Computer Vision with Explainability</p>
        </div>
        
        <div className="header-controls">
          <motion.button
            className="theme-toggle"
            onClick={toggleTheme}
            whileHover={{ scale: 1.1 }}
            whileTap={{ scale: 0.9 }}
            title={`Switch to ${state.theme === 'light' ? 'dark' : 'light'} theme`}
          >
            {state.theme === 'light' ? '🌙' : '☀️'}
          </motion.button>
          
          <motion.button
            className="reset-button"
            onClick={resetApp}
            whileHover={{ scale: 1.1 }}
            whileTap={{ scale: 0.9 }}
            title="Reset app"
          >
            <RefreshCw size={20} />
          </motion.button>
        </div>
      </motion.header>

      <main className="main-content">
        <div className="content-grid">
          {/* Image Upload Section */}
          <motion.section
            className="upload-section"
            initial={{ opacity: 0, x: -50 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.8, delay: 0.2 }}
          >
            <div className="section-header">
              <h2>📸 Image Upload</h2>
              <p>Drag & drop or click to select an image</p>
            </div>

            <div
              {...getRootProps()}
              className={`dropzone ${isDragActive ? 'active' : ''}`}
            >
              <input {...getInputProps()} />
              <div className="dropzone-content">
                <Upload size={48} />
                <p className="dropzone-text">
                  {isDragActive ? 'Drop the image here' : 'Drag & drop an image here, or click to select'}
                </p>
                <p className="dropzone-subtext">
                  Supports: JPEG, PNG, GIF, BMP, WebP (max 10MB)
                </p>
              </div>
            </div>

            {state.imagePreview && (
              <motion.div
                className="image-preview"
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.5 }}
              >
                <img src={state.imagePreview} alt="Preview" />
                <div className="image-info">
                  <p><strong>File:</strong> {state.selectedImage?.name}</p>
                  <p><strong>Size:</strong> {(state.selectedImage?.size! / 1024 / 1024).toFixed(2)} MB</p>
                </div>
              </motion.div>
            )}
          </motion.section>

          {/* Settings Section */}
          <motion.section
            className="settings-section"
            initial={{ opacity: 0, x: 50 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.8, delay: 0.3 }}
          >
            <div className="section-header">
              <h2>⚙️ Settings</h2>
              <p>Configure AI model and options</p>
            </div>

            <div className="settings-grid">
              <div className="setting-group">
                <label>AI Model</label>
                <select
                  value={state.selectedModel}
                  onChange={(e) => setState(prev => ({ ...prev, selectedModel: e.target.value }))}
                  className="setting-select"
                >
                  {availableModels.map(model => (
                    <option key={model} value={model}>
                      {model.charAt(0).toUpperCase() + model.slice(1)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="setting-group">
                <label>Custom Domain</label>
                <select
                  value={state.customDomain}
                  onChange={(e) => setState(prev => ({ ...prev, customDomain: e.target.value }))}
                  className="setting-select"
                >
                  <option value="">All Categories</option>
                  {customDomains.map(domain => (
                    <option key={domain} value={domain}>
                      {domain.charAt(0).toUpperCase() + domain.slice(1)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="setting-group">
                <label className="checkbox-label">
                  <input
                    type="checkbox"
                    checked={state.includeGradcam}
                    onChange={(e) => setState(prev => ({ ...prev, includeGradcam: e.target.checked }))}
                  />
                  <span>Include Grad-CAM</span>
                </label>
              </div>
            </div>

            <div className="action-buttons">
              <motion.button
                className="classify-button"
                onClick={classifyImage}
                disabled={!state.selectedImage || state.loading}
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
              >
                <Brain size={20} />
                {state.loading ? 'Classifying...' : 'Classify Image'}
              </motion.button>

              <motion.button
                className="compare-button"
                onClick={compareModels}
                disabled={!state.selectedImage || state.loading}
                whileHover={{ scale: 1.05 }}
                whileTap={{ scale: 0.95 }}
              >
                <TrendingUp size={20} />
                Compare Models
              </motion.button>
            </div>
          </motion.section>

          {/* Results Section */}
          <AnimatePresence>
            {state.classificationResult && (
              <motion.section
                className="results-section"
                initial={{ opacity: 0, y: 50 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -50 }}
                transition={{ duration: 0.5 }}
              >
                <div className="section-header">
                  <h2>🎯 Classification Results</h2>
                  <p>AI predictions and analysis</p>
                </div>

                <div className="results-grid">
                  {/* Top Prediction */}
                  <div className="result-card top-prediction">
                    <div className="card-header">
                      <h3>Top Prediction</h3>
                      <div className="confidence-badge">
                        {state.classificationResult.prediction.top_prediction.confidence}%
                      </div>
                    </div>
                    <div className="prediction-content">
                      <div className="prediction-name">
                        {state.classificationResult.prediction.top_prediction.class_name}
                      </div>
                      <div className="prediction-model">
                        Model: {state.classificationResult.prediction.model_name}
                      </div>
                    </div>
                  </div>

                  {/* Confidence Chart */}
                  <div className="result-card">
                    <h3>Confidence Scores</h3>
                    <div className="chart-container">
                      <ResponsiveContainer width="100%" height={200}>
                        <BarChart data={state.classificationResult.prediction.predictions.slice(0, 5)}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis 
                            dataKey="class_name" 
                            angle={-45}
                            textAnchor="end"
                            height={80}
                            fontSize={10}
                          />
                          <YAxis />
                          <Tooltip />
                          <Bar dataKey="confidence" fill="#667eea" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Quality Metrics */}
                  <div className="result-card">
                    <h3>Image Quality</h3>
                    <div className="metrics-grid">
                      <div className="metric">
                        <span className="metric-label">Brightness</span>
                        <span className="metric-value">{state.classificationResult.quality_metrics.brightness}</span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">Contrast</span>
                        <span className="metric-value">{state.classificationResult.quality_metrics.contrast}</span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">Sharpness</span>
                        <span className="metric-value">{state.classificationResult.quality_metrics.sharpness}</span>
                      </div>
                      <div className="metric">
                        <span className="metric-label">Resolution</span>
                        <span className="metric-value">{state.classificationResult.quality_metrics.resolution}</span>
                      </div>
                    </div>
                  </div>

                  {/* Grad-CAM Visualization */}
                  {state.classificationResult.gradcam && (
                    <div className="result-card gradcam-card">
                      <h3>Grad-CAM Visualization</h3>
                      <div className="gradcam-container">
                        <img 
                          src={`data:image/png;base64,${state.classificationResult.gradcam}`} 
                          alt="Grad-CAM heatmap"
                          className="gradcam-image"
                        />
                        <p className="gradcam-description">
                          Heat map showing which parts of the image the AI model focused on for classification.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </motion.section>
            )}
          </AnimatePresence>

          {/* Error Display */}
          {state.error && (
            <motion.div
              className="error-message"
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.3 }}
            >
              <h3>❌ Error</h3>
              <p>{state.error}</p>
            </motion.div>
          )}
        </div>
      </main>

      <motion.footer 
        className="app-footer"
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ duration: 0.8, delay: 0.6 }}
      >
        <p>Powered by PyTorch • FastAPI • React • Made with ❤️</p>
      </motion.footer>
    </div>
  );
};

export default App;


