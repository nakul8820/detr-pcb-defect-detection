# 🌐 Web Application - Step-by-Step Guide

Complete guide to using the PCB Defect Detection web application.

## 📋 Table of Contents

1. [Installation](#installation)
2. [Starting the Application](#starting-the-application)
3. [Using the Web Interface](#using-the-web-interface)
4. [Using the API Programmatically](#using-the-api-programmatically)
5. [Troubleshooting](#troubleshooting)
6. [Advanced Usage](#advanced-usage)

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- Trained model checkpoint
- 4GB+ RAM (8GB+ recommended)
- Modern web browser

### Step 1: Install Dependencies

```bash
# Navigate to project directory
cd detr-pcb-defect-detection

# Install all dependencies
pip install -r requirements.txt
```

### Step 2: Verify Model Checkpoint

```bash
# Check if checkpoint exists
ls -la checkpoints/best_model.pt

# If not, train a model first or copy your checkpoint
cp path/to/your/checkpoint.pt checkpoints/best_model.pt
```

### Step 3: Test Installation

```bash
python -c "import fastapi; import uvicorn; print('✅ Ready!')"
```

## 🎬 Starting the Application

### Method 1: Direct Python

```bash
python app/main.py
```

Expected output:
```
============================================================
Starting PCB Defect Detection API Server...
============================================================
✅ Model loaded from: checkpoints/best_model.pt
Server will run at: http://localhost:8000
API Documentation: http://localhost:8000/docs
Login page: http://localhost:8000/login-page

Test credentials:
  Username: student, Password: pcb123
  Username: admin, Password: admin123
============================================================
INFO:     Started server process
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### Method 2: Uvicorn with Auto-reload (Development)

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Method 3: Custom Port

```bash
# If port 8000 is in use
python app/main.py --port 8080
# Or
uvicorn app.main:app --port 8080
```

### Method 4: Production Mode

```bash
# Multiple workers for production
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

## 🖥️ Using the Web Interface

### Step 1: Access Home Page

1. Open browser
2. Navigate to: **http://localhost:8000**
3. You'll see the welcome page with system information

![Home Page](../experiments/results/app_home.png)

### Step 2: Login

1. Click the **"Login"** button or navigate to http://localhost:8000/login-page
2. Enter credentials:
   - Username: `student`
   - Password: `pcb123`
3. Click **"Login"**
4. You'll be redirected to the upload page

![Login Page](../experiments/results/app_login.png)

### Step 3: Upload PCB Image

1. On the upload page, you'll see "Upload PCB Image for Defect Detection"
2. Click **"Choose Image"** button
3. Select a PCB image from your computer (.jpg, .png, .jpeg)
4. Preview will appear showing your selected image
5. File name will be displayed

![Upload Interface](../experiments/results/app_upload.png)

### Step 4: Detect Defects

1. Click the **"Detect Defects"** button
2. Wait for processing (usually 1-5 seconds)
3. Loading message will appear: "Detecting Defects..."

### Step 5: View Results

Results will display with:

1. **Side-by-Side Comparison**
   - Left: Original PCB image
   - Right: Annotated image with detected defects

2. **Defect Details**
   - Defect type (e.g., "short", "missing_hole")
   - Confidence score (e.g., 87.5%)
   - Bounding box coordinates

3. **Summary**
   - Total number of defects found
   - Image filename

![Results View](../experiments/results/app_results.png)

### Step 6: Additional Actions

- **Click images to zoom**: Click on any image for full-size view
- **Upload another image**: Select new file and click "Detect Defects"
- **Logout**: Click the "Logout" button in top-right corner

## 💻 Using the API Programmatically

### Example 1: Python Script

```python
import requests
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
USERNAME = "student"
PASSWORD = "pcb123"
IMAGE_PATH = "test_images/pcb_sample.jpg"

# Step 1: Login
print("Logging in...")
login_data = {"username": USERNAME, "password": PASSWORD}
response = requests.post(f"{BASE_URL}/login", data=login_data)
response.raise_for_status()
session_id = response.json()["session_id"]
print(f"✅ Logged in. Session: {session_id[:8]}...")

# Step 2: Upload and detect
print(f"Uploading image: {IMAGE_PATH}")
with open(IMAGE_PATH, "rb") as f:
    files = {"file": f}
    data = {"session_id": session_id}
    response = requests.post(f"{BASE_URL}/predict", files=files, data=data)
    response.raise_for_status()

# Step 3: Process results
results = response.json()
print(f"\n🔍 Detection Results:")
print(f"   Image: {results['filename']}")
print(f"   Defects found: {results['num_defects']}")

if results['defects']:
    print("\n   Detected defects:")
    for i, defect in enumerate(results['defects'], 1):
        print(f"   {i}. {defect['class']}")
        print(f"      Confidence: {defect['confidence']*100:.1f}%")
        print(f"      Location: {defect['bbox']}")
else:
    print("   ✅ No defects detected!")

# Step 4: Logout
print("\nLogging out...")
requests.post(f"{BASE_URL}/logout", data={"session_id": session_id})
print("✅ Done!")
```

### Example 2: Batch Processing

```python
import requests
from pathlib import Path
import json

BASE_URL = "http://localhost:8000"

# Login once
response = requests.post(f"{BASE_URL}/login", 
                        data={"username": "student", "password": "pcb123"})
session_id = response.json()["session_id"]

# Process multiple images
image_dir = Path("test_images")
results_all = []

for image_path in image_dir.glob("*.jpg"):
    print(f"Processing: {image_path.name}")
    
    with open(image_path, "rb") as f:
        files = {"file": f}
        data = {"session_id": session_id}
        response = requests.post(f"{BASE_URL}/predict", files=files, data=data)
        
    if response.ok:
        result = response.json()
        results_all.append({
            "filename": result["filename"],
            "num_defects": result["num_defects"],
            "defects": result["defects"]
        })
        print(f"  ✅ {result['num_defects']} defects found")
    else:
        print(f"  ❌ Error: {response.json()['detail']}")

# Save results
with open("batch_results.json", "w") as f:
    json.dump(results_all, f, indent=2)

print(f"\n✅ Processed {len(results_all)} images")

# Logout
requests.post(f"{BASE_URL}/logout", data={"session_id": session_id})
```

### Example 3: Save Annotated Images

```python
import requests
import base64
from PIL import Image
from io import BytesIO

BASE_URL = "http://localhost:8000"

# Login and detect (as before)
# ... login code ...

with open("test.jpg", "rb") as f:
    response = requests.post(f"{BASE_URL}/predict", 
                            files={"file": f},
                            data={"session_id": session_id})

results = response.json()

# Save annotated image
if "annotated_image" in results:
    img_data = base64.b64decode(results["annotated_image"])
    img = Image.open(BytesIO(img_data))
    img.save("annotated_output.png")
    print("✅ Annotated image saved!")

# Save original image
if "original_image" in results:
    img_data = base64.b64decode(results["original_image"])
    img = Image.open(BytesIO(img_data))
    img.save("original_output.png")
    print("✅ Original image saved!")
```

## 🐛 Troubleshooting

### Issue 1: Port Already in Use

**Error**: `[Errno 48] Address already in use`

**Solution**:
```bash
# Find process using port 8000
lsof -i :8000
# Or on Windows
netstat -ano | findstr :8000

# Kill the process
kill -9 <PID>

# Or use different port
uvicorn app.main:app --port 8001
```

### Issue 2: Model Not Found

**Error**: `Checkpoint not found at checkpoints/best_model.pt`

**Solution**:
```bash
# Check if checkpoint exists
ls checkpoints/

# Copy your trained model
cp path/to/your/model.pt checkpoints/best_model.pt

# Or set environment variable
export MODEL_CHECKPOINT="path/to/your/model.pt"
python app/main.py
```

### Issue 3: Login Fails

**Error**: "Invalid username or password"

**Solution**:
- Verify you're using correct credentials
- Default credentials:
  - student / pcb123
  - admin / admin123
  - inspector / inspect123
- Check `app/main.py` for current user list in `VALID_USERS`

### Issue 4: Slow Inference

**Problem**: Detection takes >10 seconds

**Solutions**:

1. **Use GPU** (if available):
   ```python
   # In app/main.py, check DEVICE variable
   print(f"Using device: {DEVICE}")
   ```

2. **Reduce image size**:
   ```python
   # Add before inference in app/main.py
   max_size = 1024
   if max(image.width, image.height) > max_size:
       image.thumbnail((max_size, max_size))
   ```

3. **Use TorchScript** (advanced):
   ```python
   # Compile model for faster inference
   model = torch.jit.script(model)
   ```

### Issue 5: Upload Fails

**Error**: "File must be an image"

**Solution**:
- Ensure file is a valid image (.jpg, .png, .jpeg)
- Check file is not corrupted
- Try different image format
- Verify file size is reasonable (<10MB)

### Issue 6: Session Expired

**Error**: "Not authenticated. Please log in first"

**Solution**:
- Login again
- Sessions expire on server restart
- Check browser console for errors
- Clear browser cache and cookies

## 🎓 Advanced Usage

### Custom Confidence Threshold

Modify in `app/main.py`:

```python
# Line ~75
THRESHOLD = 0.5  # Change to 0.3 (more detections) or 0.7 (fewer, more confident)
```

### Add New Users

Edit `app/main.py`:

```python
VALID_USERS = {
    "student": "pcb123",
    "admin": "admin123",
    "inspector": "inspect123",
    "new_user": "new_password",  # Add your users here
}
```

### Enable CORS (for frontend apps)

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Update with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```

### Add Request Logging

```python
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

@app.post("/predict")
async def predict_defects(...):
    logger.info(f"Prediction request from {username} for {file.filename}")
    # ... rest of code
```

### Batch Endpoint (Advanced)

Add to `app/main.py`:

```python
@app.post("/predict-batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    session_id: str = Form(...)
):
    """Process multiple images at once"""
    username = verify_session(session_id)
    results = []
    
    for file in files:
        # Process each file
        result = await process_single_image(file)
        results.append(result)
    
    return {"batch_results": results}
```

## 📊 Performance Tips

1. **Warm-up**: First inference is slower (model loading)
2. **GPU**: 10-20x faster than CPU
3. **Image size**: Smaller images = faster inference
4. **Batch size**: Process multiple images together
5. **Caching**: Cache results for identical images

## 🔒 Security Checklist for Production

- [ ] Change default passwords
- [ ] Use environment variables for secrets
- [ ] Enable HTTPS/SSL
- [ ] Add rate limiting
- [ ] Implement proper authentication (JWT/OAuth)
- [ ] Validate file uploads (size, type, content)
- [ ] Add logging and monitoring
- [ ] Use reverse proxy (nginx)
- [ ] Set up firewall rules
- [ ] Regular security updates

## 📝 Next Steps

1. Try the web interface with your PCB images
2. Test the API programmatically
3. Customize for your use case
4. Deploy to production server
5. Add monitoring and analytics
6. Integrate with your QA workflow

For more information, see [app/README.md](README.md).

---

**Questions or issues?** Open an issue on GitHub or check the [Troubleshooting](#troubleshooting) section.
