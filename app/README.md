# 🚀 FastAPI Web Application

A production-ready web application for PCB defect detection with authentication, file upload, and real-time inference.

## 📋 Features

- **🔐 User Authentication**: Session-based login system
- **📸 Image Upload**: Drag-and-drop interface for PCB images
- **🔬 Real-time Detection**: Instant defect detection with visual feedback
- **📊 Side-by-Side Comparison**: View original and annotated images
- **📱 Responsive Design**: Modern, glassmorphic UI
- **📝 API Documentation**: Auto-generated Swagger/OpenAPI docs
- **🎯 Multiple Users**: Support for different user roles

## 🏗️ Architecture

```
app/
├── main.py              # FastAPI application
├── templates/           # HTML templates
│   ├── login_page.html
│   ├── upload_page.html
│   └── pcb_page.html
├── static/             # Static assets (optional)
│   └── css/
└── models/             # Place model checkpoints here
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt

# Additional dependencies for the web app
pip install fastapi uvicorn python-multipart
```

### 2. Prepare Model Checkpoint

Place your trained model checkpoint in the `checkpoints/` directory:

```bash
# Option 1: Use best model from training
cp checkpoints/best_model.pt checkpoints/best_model.pt

# Option 2: Use focal loss fine-tuned model
cp checkpoints/focal_best.pt checkpoints/best_model.pt

# Option 3: Download the weights from kaggle 
following link will take you to the weights 
https://www.kaggle.com/datasets/nakul8820/pcb-project-pre-trained-weights
```

### 3. Run the Application

```bash
# From project root directory
python app/main.py
```

Or using uvicorn directly:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. Access the Application

Open your browser and navigate to:

- **Home Page**: http://localhost:8000
- **Login Page**: http://localhost:8000/login-page
- **API Docs**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 👥 Test Credentials

The application comes with pre-configured test users:

| Username | Password | Role |
|----------|----------|------|
| student | pcb123 | Basic user |
| admin | admin123 | Administrator |
| inspector | inspect123 | QA Inspector |

> ⚠️ **Important**: Change these credentials in production!

## 📚 API Endpoints

### Public Endpoints

#### `GET /`
Home page with system information

#### `GET /login-page`
Login interface

#### `GET /docs`
Interactive API documentation (Swagger UI)

### Authentication Endpoints

#### `POST /login`
Login with username and password

**Request**:
```json
{
  "username": "student",
  "password": "pcb123"
}
```

**Response**:
```json
{
  "message": "Login successful",
  "username": "student",
  "session_id": "abc123..."
}
```

### Protected Endpoints

#### `POST /predict`
Detect defects in uploaded PCB image (requires authentication)

**Request** (multipart/form-data):
- `file`: Image file (.jpg, .png, etc.)
- `session_id`: Session ID from login

**Response**:
```json
{
  "message": "Inference completed successfully",
  "filename": "pcb_sample.jpg",
  "username": "student",
  "num_defects": 3,
  "defects": [
    {
      "class": "short",
      "confidence": 0.87,
      "bbox": [150.2, 200.5, 180.3, 230.8],
      "color": "#e6194b"
    }
  ],
  "original_image": "base64_encoded_image...",
  "annotated_image": "base64_encoded_image..."
}
```

#### `POST /logout`
Logout and invalidate session

**Request**:
```json
{
  "session_id": "abc123..."
}
```

## 🎯 Usage Flow

### 1. Web Interface Usage

1. **Access Home**: Navigate to http://localhost:8000
2. **Login**: Click "Login" button
3. **Upload Image**: 
   - Click "Choose Image" button
   - Select PCB image file
   - Click "Detect Defects"
4. **View Results**: 
   - See side-by-side comparison
   - Check defect details with confidence scores
   - Bounding boxes highlighted on image
5. **Logout**: Click logout button when done

### 2. API Usage (Programmatic)

```python
import requests

# Base URL
BASE_URL = "http://localhost:8000"

# Login
login_data = {"username": "student", "password": "pcb123"}
response = requests.post(f"{BASE_URL}/login", data=login_data)
session_id = response.json()["session_id"]

# Upload image for detection
with open("test_pcb.jpg", "rb") as f:
    files = {"file": f}
    data = {"session_id": session_id}
    response = requests.post(f"{BASE_URL}/predict", files=files, data=data)
    
results = response.json()
print(f"Detected {results['num_defects']} defects")

for i, defect in enumerate(results['defects'], 1):
    print(f"Defect {i}: {defect['class']} ({defect['confidence']*100:.1f}%)")

# Logout
requests.post(f"{BASE_URL}/logout", data={"session_id": session_id})
```

### 3. cURL Usage

```bash
# Login
curl -X POST "http://localhost:8000/login" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=student&password=pcb123"

# Response: {"session_id":"abc123..."}

# Predict
curl -X POST "http://localhost:8000/predict" \
  -F "file=@test_pcb.jpg" \
  -F "session_id=abc123..."

# Logout
curl -X POST "http://localhost:8000/logout" \
  -d "session_id=abc123..."
```

## ⚙️ Configuration

### Environment Variables

```bash
# Model checkpoint path
export MODEL_CHECKPOINT="checkpoints/focal_best.pt"

# Confidence threshold (optional)
export DETECTION_THRESHOLD="0.5"

# Port configuration
export PORT="8000"
```

### Application Settings

Edit `app/main.py` to customize:

```python
# User credentials
VALID_USERS = {
    "your_username": "your_password",
    # Add more users as needed
}

# Model configuration
MODEL_NAME = "SenseTime/deformable-detr"
THRESHOLD = 0.5  # Detection confidence threshold
DEFECT_CLASSES = [...]  # Update if you have different classes
```

## 🎨 UI Customization

The application uses a modern glassmorphic design. To customize:

1. **Colors**: Edit CSS in `main.py` (inline styles) or create `static/css/style.css`
2. **Logo**: Add your logo in `static/images/logo.png`
3. **Background**: Change background image URL in CSS
4. **Theme**: Modify color scheme in style tags

## 🔒 Security Considerations

### Current Implementation (Development)

- ⚠️ Simple session-based auth (in-memory)
- ⚠️ Hardcoded credentials
- ⚠️ No HTTPS/SSL
- ⚠️ No rate limiting

### Production Recommendations

1. **Authentication**:
   - Use JWT tokens instead of session IDs
   - Implement OAuth2 or API keys
   - Store credentials in secure database (hashed with bcrypt)

2. **HTTPS**:
   - Enable SSL/TLS
   - Use reverse proxy (nginx)
   - Get SSL certificate (Let's Encrypt)

3. **Rate Limiting**:
   ```python
   from slowapi import Limiter
   limiter = Limiter(key_func=get_remote_address)
   
   @app.post("/predict")
   @limiter.limit("10/minute")
   async def predict_defects(...):
       ...
   ```

4. **Input Validation**:
   - File size limits
   - Image format validation
   - Sanitize file names

5. **Environment Variables**:
   ```python
   from pydantic import BaseSettings
   
   class Settings(BaseSettings):
       secret_key: str
       database_url: str
       model_path: str
       
       class Config:
           env_file = ".env"
   ```

## 📊 Performance Optimization

### 1. Model Loading

Current: Model loads at startup (good for production)

```python
# Lazy loading (alternative for development)
@app.on_event("startup")
async def load_model():
    global model, processor
    # Load model here
```

### 2. Image Processing

- Use async/await for I/O operations
- Implement caching for repeated images
- Batch processing for multiple images

### 3. Response Optimization

- Compress images before base64 encoding
- Use CDN for static assets
- Enable gzip compression

## 🐛 Troubleshooting

### Model Not Loading

**Issue**: `Checkpoint not found` error

**Solution**:
```bash
# Check checkpoint path
ls -la checkpoints/

# Update path in main.py or set environment variable
export MODEL_CHECKPOINT="path/to/your/checkpoint.pt"
```

### CUDA Out of Memory

**Issue**: GPU memory error during inference

**Solution**:
```python
# In main.py, force CPU mode
DEVICE = "cpu"

# Or reduce batch size / image size
```

### Port Already in Use

**Issue**: `Address already in use`

**Solution**:
```bash
# Find process using port 8000
lsof -i :8000

# Kill the process
kill -9 <PID>

# Or use different port
uvicorn app.main:app --port 8001
```

### Slow Inference

**Issue**: Detection takes >10 seconds

**Possible causes**:
1. Running on CPU (use GPU if available)
2. Large image size (resize before inference)
3. Model not optimized (consider TorchScript)

**Solutions**:
```python
# Resize large images
max_size = 1024
if max(W, H) > max_size:
    scale = max_size / max(W, H)
    W_new = int(W * scale)
    H_new = int(H * scale)
    image = image.resize((W_new, H_new))
```

## 📦 Deployment

### Docker Deployment

Create `Dockerfile`:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["python", "app/main.py"]
```

Build and run:

```bash
docker build -t pcb-detection-app .
docker run -p 8000:8000 -v $(pwd)/checkpoints:/app/checkpoints pcb-detection-app
```

### Cloud Deployment

**AWS EC2**:
```bash
# On EC2 instance
git clone <your-repo>
cd detr-pcb-defect-detection
pip install -r requirements.txt
python app/main.py
```

**Google Cloud Run**:
```bash
gcloud builds submit --tag gcr.io/PROJECT_ID/pcb-detection
gcloud run deploy --image gcr.io/PROJECT_ID/pcb-detection --platform managed
```

**Heroku**:
```bash
heroku create pcb-detection-app
git push heroku main
```

## 📝 API Testing

### Using Swagger UI

1. Navigate to http://localhost:8000/docs
2. Click "Try it out" on any endpoint
3. Fill in parameters
4. Click "Execute"
5. View response

### Using Postman

1. Import endpoints from http://localhost:8000/openapi.json
2. Create collection
3. Add authorization header
4. Test endpoints

## 🔄 Integration with Training Pipeline

The web app uses models trained with the training pipeline:

```bash
# Train model
python scripts/train.py --epochs 50

# Fine-tune with focal loss
python scripts/advanced/focal_loss_training.py

# Use in web app
export MODEL_CHECKPOINT="checkpoints/focal_best.pt"
python app/main.py
```

## 📊 Monitoring

Add logging and monitoring:

```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@app.post("/predict")
async def predict_defects(...):
    logger.info(f"Prediction request from user: {username}")
    # ... rest of code
```

## 🤝 Contributing

To improve the web application:

1. Add user management database
2. Implement file upload limits
3. Add batch prediction support
4. Create admin dashboard
5. Add metrics and analytics
6. Implement model versioning

See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Uvicorn Documentation](https://www.uvicorn.org/)
- [Pydantic Documentation](https://pydantic-docs.helpmanual.io/)

---

**Note**: This is a development application. For production deployment, implement proper security measures, database integration, and error handling.
