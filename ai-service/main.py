from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import torch
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import cv2
from PIL import Image
import io
import base64
from typing import List, Dict, Any, Optional
import uvicorn
import json
from datetime import datetime
import os

app = FastAPI(title="AI Image Classification Service", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
models_dict = {}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ImageNet class labels
with open('imagenet_classes.json', 'r') as f:
    imagenet_classes = json.load(f)

# Custom classes for specific domains
custom_classes = {
    "animals": ["cat", "dog", "bird", "fish", "horse", "cow", "sheep", "pig", "elephant", "lion"],
    "vehicles": ["car", "truck", "bus", "motorcycle", "bicycle", "airplane", "train", "boat", "helicopter"],
    "food": ["pizza", "burger", "cake", "bread", "apple", "banana", "orange", "grape", "strawberry"],
    "objects": ["book", "phone", "laptop", "chair", "table", "lamp", "clock", "camera", "television"]
}

def load_models():
    """Load multiple pre-trained models"""
    global models_dict
    
    print("🤖 Loading AI models...")
    
    # ResNet50
    try:
        resnet50 = models.resnet50(pretrained=True)
        resnet50.eval()
        models_dict['resnet50'] = resnet50.to(device)
        print("✅ ResNet50 loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load ResNet50: {e}")
    
    # MobileNetV2
    try:
        mobilenet = models.mobilenet_v2(pretrained=True)
        mobilenet.eval()
        models_dict['mobilenet'] = mobilenet.to(device)
        print("✅ MobileNetV2 loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load MobileNetV2: {e}")
    
    # EfficientNet (if available)
    try:
        efficientnet = models.efficientnet_b0(pretrained=True)
        efficientnet.eval()
        models_dict['efficientnet'] = efficientnet.to(device)
        print("✅ EfficientNet loaded successfully")
    except Exception as e:
        print(f"❌ Failed to load EfficientNet: {e}")
    
    print(f"🎯 {len(models_dict)} models loaded and ready!")

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """Preprocess image for model inference"""
    try:
        # Convert bytes to PIL Image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Define transforms
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Apply transforms
        image_tensor = transform(image).unsqueeze(0)
        return image_tensor.to(device)
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image preprocessing failed: {str(e)}")

def predict_with_model(model_name: str, image_tensor: torch.Tensor) -> Dict[str, Any]:
    """Make prediction with a specific model"""
    if model_name not in models_dict:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    model = models_dict[model_name]
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
        # Get top 5 predictions
        top5_prob, top5_indices = torch.topk(probabilities, 5)
        
        predictions = []
        for i in range(5):
            class_id = top5_indices[i].item()
            confidence = top5_prob[i].item()
            class_name = imagenet_classes.get(str(class_id), f"Class {class_id}")
            
            predictions.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence * 100, 2)
            })
    
    return {
        "model_name": model_name,
        "predictions": predictions,
        "top_prediction": predictions[0]
    }

def generate_gradcam(model_name: str, image_tensor: torch.Tensor, target_class: int) -> str:
    """Generate Grad-CAM visualization"""
    if model_name not in models_dict:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    model = models_dict[model_name]
    
    # Enable gradient computation
    model.eval()
    image_tensor.requires_grad_(True)
    
    # Forward pass
    outputs = model(image_tensor)
    target_score = outputs[0, target_class]
    
    # Backward pass
    model.zero_grad()
    target_score.backward()
    
    # Get gradients
    gradients = image_tensor.grad.data
    
    # Generate Grad-CAM
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
    
    # Get activations from the last convolutional layer
    activations = None
    def hook_fn(module, input, output):
        nonlocal activations
        activations = output
    
    # Register hook for ResNet
    if model_name == 'resnet50':
        hook = model.layer4[-1].register_forward_hook(hook_fn)
    elif model_name == 'mobilenet':
        hook = model.features[-1].register_forward_hook(hook_fn)
    else:
        hook = None
    
    # Forward pass to get activations
    _ = model(image_tensor)
    
    if hook:
        hook.remove()
    
    if activations is not None:
        # Weight activations by gradients
        for i in range(activations.size(1)):
            activations[:, i, :, :] *= pooled_gradients[i]
        
        # Generate heatmap
        heatmap = torch.mean(activations, dim=1).squeeze()
        heatmap = torch.nn.functional.relu(heatmap)
        heatmap = heatmap / torch.max(heatmap)
        
        # Convert to numpy
        heatmap = heatmap.cpu().numpy()
        
        # Resize heatmap to original image size
        heatmap = cv2.resize(heatmap, (224, 224))
        
        # Convert to base64
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        _, buffer = cv2.imencode('.png', heatmap_uint8)
        heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return heatmap_base64
    
    return None

def analyze_image_quality(image_bytes: bytes) -> Dict[str, Any]:
    """Analyze image quality metrics"""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Calculate metrics
        brightness = np.mean(img_array)
        contrast = np.std(img_array)
        
        # Calculate sharpness (Laplacian variance)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Calculate color distribution
        color_variance = np.var(img_array, axis=(0, 1))
        
        return {
            "brightness": round(float(brightness), 2),
            "contrast": round(float(contrast), 2),
            "sharpness": round(float(sharpness), 2),
            "color_variance": [round(float(v), 2) for v in color_variance],
            "resolution": f"{image.width}x{image.height}",
            "aspect_ratio": round(image.width / image.height, 2)
        }
    
    except Exception as e:
        return {"error": f"Quality analysis failed: {str(e)}"}

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup"""
    load_models()

@app.get("/")
async def root():
    return {
        "message": "🤖 AI Image Classification Service",
        "version": "1.0.0",
        "status": "active",
        "models": list(models_dict.keys()),
        "device": str(device),
        "features": [
            "Multi-model inference",
            "Grad-CAM explainability",
            "Batch processing",
            "Image quality analysis",
            "Custom model support"
        ]
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": len(models_dict),
        "device": str(device),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/models")
async def get_models():
    """Get list of available models"""
    return {
        "available_models": list(models_dict.keys()),
        "model_info": {
            model_name: {
                "type": model_name,
                "parameters": sum(p.numel() for p in model.parameters()),
                "device": str(next(model.parameters()).device)
            }
            for model_name, model in models_dict.items()
        }
    }

@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    model_name: str = "resnet50",
    include_gradcam: bool = False,
    custom_domain: Optional[str] = None
):
    """Predict image class using specified model"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Preprocess image
        image_tensor = preprocess_image(image_bytes)
        
        # Make prediction
        prediction_result = predict_with_model(model_name, image_tensor)
        
        # Generate Grad-CAM if requested
        gradcam_data = None
        if include_gradcam:
            gradcam_data = generate_gradcam(
                model_name, 
                image_tensor, 
                prediction_result["top_prediction"]["class_id"]
            )
        
        # Analyze image quality
        quality_metrics = analyze_image_quality(image_bytes)
        
        # Filter predictions by custom domain if specified
        if custom_domain and custom_domain in custom_classes:
            domain_classes = custom_classes[custom_domain]
            filtered_predictions = [
                p for p in prediction_result["predictions"]
                if any(domain_class in p["class_name"].lower() for domain_class in domain_classes)
            ]
            if filtered_predictions:
                prediction_result["predictions"] = filtered_predictions[:5]
                prediction_result["top_prediction"] = filtered_predictions[0]
        
        return {
            "success": True,
            "prediction": prediction_result,
            "gradcam": gradcam_data,
            "quality_metrics": quality_metrics,
            "processing_time": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    model_name: str = "resnet50",
    include_gradcam: bool = False
):
    """Predict multiple images"""
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
    
    results = []
    
    for file in files:
        try:
            # Validate file type
            if not file.content_type.startswith('image/'):
                results.append({
                    "filename": file.filename,
                    "error": "File must be an image"
                })
                continue
            
            # Read image bytes
            image_bytes = await file.read()
            
            # Preprocess image
            image_tensor = preprocess_image(image_bytes)
            
            # Make prediction
            prediction_result = predict_with_model(model_name, image_tensor)
            
            # Generate Grad-CAM if requested
            gradcam_data = None
            if include_gradcam:
                gradcam_data = generate_gradcam(
                    model_name, 
                    image_tensor, 
                    prediction_result["top_prediction"]["class_id"]
                )
            
            # Analyze image quality
            quality_metrics = analyze_image_quality(image_bytes)
            
            results.append({
                "filename": file.filename,
                "success": True,
                "prediction": prediction_result,
                "gradcam": gradcam_data,
                "quality_metrics": quality_metrics
            })
        
        except Exception as e:
            results.append({
                "filename": file.filename,
                "error": str(e)
            })
    
    return {
        "success": True,
        "results": results,
        "total_images": len(files),
        "successful_predictions": len([r for r in results if r.get("success", False)]),
        "processing_time": datetime.now().isoformat()
    }

@app.post("/compare/models")
async def compare_models(
    file: UploadFile = File(...),
    models: List[str] = ["resnet50", "mobilenet"]
):
    """Compare predictions across multiple models"""
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Preprocess image
        image_tensor = preprocess_image(image_bytes)
        
        # Get predictions from all specified models
        model_predictions = {}
        for model_name in models:
            if model_name in models_dict:
                prediction_result = predict_with_model(model_name, image_tensor)
                model_predictions[model_name] = prediction_result
        
        # Analyze image quality
        quality_metrics = analyze_image_quality(image_bytes)
        
        return {
            "success": True,
            "model_predictions": model_predictions,
            "quality_metrics": quality_metrics,
            "comparison_summary": {
                "models_compared": len(model_predictions),
                "consensus_top_class": max(
                    [pred["top_prediction"]["class_name"] for pred in model_predictions.values()],
                    key=[pred["top_prediction"]["class_name"] for pred in model_predictions.values()].count
                ) if model_predictions else None
            },
            "processing_time": datetime.now().isoformat()
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model comparison failed: {str(e)}")

@app.get("/domains")
async def get_custom_domains():
    """Get available custom classification domains"""
    return {
        "available_domains": list(custom_classes.keys()),
        "domain_classes": custom_classes
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)


