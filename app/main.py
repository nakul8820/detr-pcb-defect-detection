# Import 
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from typing import Optional, Dict, List
import uvicorn
from PIL import Image
import io
import secrets
import base64

# APP

app = FastAPI(
    title = "PCB Defect Detection System",
    description='Simple API for detecting defects in PCB images',
    version="1.0.0"
)

# Serve static files (optional - for custom CSS/images)
# app.mount("/static", StaticFiles(directory="app/static"), name="static")

# Simple Authentication System

VALID_USERS = {
    "student":"pcb123",
    "admin":"admin123",
    "inspector":"inspect123"
}

# Dictionary to store active session
active_sessions: Dict[str,str] = {}

# Helper function

def generate_session_id() -> str:
    """
    Generating Random session ID 
    """
    return secrets.token_hex(16)

def verify_session(session_id: Optional[str] = None) -> str:
    """
    Check if session id is valid and return the username
    This function is used to protect routes that need authentication
    """
    if not session_id or session_id not in active_sessions:
        raise HTTPException(status_code=401, detail="Not authenticated. Please Log in first ")
    return active_sessions[session_id]


# Loading the model

import torch
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from transformers import AutoImageProcessor, DeformableDetrForObjectDetection
import torchvision.transforms as transforms

# ── Model configuration ──
DEFECT_CLASSES = ['missing_hole', 'mouse_bite', 'open_circuit',
    'short', 'spur', 'spurious_copper']

COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]
class_to_idx = {name: i for i, name in enumerate(DEFECT_CLASSES)}
idx_to_class = {v: k for k, v in class_to_idx.items()}

MODEL_NAME = "SenseTime/deformable-detr"
THRESHOLD = 0.5

DEVICE = (
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

# ── Load model & processor at startup ──
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = DeformableDetrForObjectDetection.from_pretrained(
    MODEL_NAME, num_labels=len(DEFECT_CLASSES), ignore_mismatched_sizes=True
)

# TODO: Set your actual weight path here
# Example: WEIGHT_PATH = "checkpoints/best_model.pt"
WEIGHT_PATH = os.getenv("MODEL_CHECKPOINT", "checkpoints/best_model.pt")

if os.path.exists(WEIGHT_PATH):
    ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(ckpt["model"])
    print(f"✅ Model loaded from: {WEIGHT_PATH}")
else:
    print(f"⚠️  Checkpoint not found at {WEIGHT_PATH}")
    print(f"   Please update WEIGHT_PATH or set MODEL_CHECKPOINT environment variable")

model.to(DEVICE)
model.eval()
print(f"Model loaded on {DEVICE}")

# Define API Routes (END POINTS)

@app.get("/", response_class=HTMLResponse)
async def home():
    """
    Home Page - shows a simple HTML interface
    """
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>PCB Defect Detection</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                font-family: 'Inter', Arial, sans-serif;
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                background: url('/static/bg.jpg') no-repeat center center fixed;
                background-size: cover;
                padding: 20px;
            }
            body::before {
                content: '';
                position: fixed;
                inset: 0;
                background: rgba(10, 15, 20, 0.75);
                z-index: 0;
            }
            .container {
                position: relative;
                z-index: 1;
                max-width: 700px;
                width: 100%;
                background: rgba(15, 25, 35, 0.85);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                padding: 40px;
                border-radius: 16px;
                border: 1px solid rgba(0, 200, 150, 0.2);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
            }
            h1 {
                color: #00e6a0;
                text-align: center;
                font-size: 1.8rem;
                margin-bottom: 8px;
            }
            .subtitle {
                text-align: center;
                color: rgba(255,255,255,0.6);
                font-size: 0.95rem;
                margin-bottom: 30px;
            }
            .info {
                background: rgba(0, 200, 150, 0.08);
                padding: 20px;
                border-left: 4px solid #00c896;
                border-radius: 0 8px 8px 0;
                margin: 20px 0;
            }
            .info h3 {
                color: #00e6a0;
                margin-bottom: 10px;
            }
            .info p, .info li {
                color: rgba(255,255,255,0.8);
                line-height: 1.7;
            }
            .info strong {
                color: #00e6a0;
            }
            .info ul {
                padding-left: 20px;
            }
            a {
                color: #00c896;
                text-decoration: none;
                transition: color 0.2s;
            }
            a:hover {
                color: #00e6a0;
                text-decoration: underline;
            }
            .cta-btn {
                display: block;
                width: 100%;
                padding: 14px;
                margin-top: 25px;
                background: linear-gradient(135deg, #00c896, #00a67d);
                color: white;
                border: none;
                border-radius: 8px;
                font-size: 16px;
                font-weight: 600;
                cursor: pointer;
                text-align: center;
                text-decoration: none;
                transition: transform 0.15s, box-shadow 0.2s;
            }
            .cta-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0, 200, 150, 0.3);
                color: white;
                text-decoration: none;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🔬 PCB Defect Detection System</h1>
            <p class="subtitle">AI-Powered Quality Inspection for PCB Manufacturing</p>
            <div class="info">
                <h3>Welcome, Inspector!</h3>
                <p>This system uses a Deformable DETR model to automatically detect defects in PCB (Printed Circuit Board) images.</p>
                <p style="margin-top:12px;"><strong>Available Endpoints:</strong></p>
                <ul>
                    <li><a href="/docs">/docs</a> &mdash; Interactive API documentation</li>
                    <li><a href="/login-page">/login-page</a> &mdash; Inspector login</li>
                    <li>/predict &mdash; POST endpoint for defect detection</li>
                    <li>/logout &mdash; POST endpoint to logout</li>
                </ul>
                <p style="margin-top:12px;"><strong>Test Credentials:</strong></p>
                <ul>
                    <li>Inspector: <code style="color:#00e6a0;">inspector</code> / <code style="color:#00e6a0;">inspect123</code></li>
                    <li>Admin: <code style="color:#00e6a0;">admin</code> / <code style="color:#00e6a0;">admin123</code></li>
                </ul>
            </div>
            <a href="/login-page" class="cta-btn">🔐 Go to Login</a>
        </div>
    </body>
    </html>
    """
    return html_content

@app.get("/login-page", response_class=HTMLResponse)
async def login_page():
    """
    Login page with simple HTML form
    """
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Login - PCB Inspector</title>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
        <style>
            * { box-sizing: border-box; margin: 0; padding: 0; }
            body {
                font-family: 'Inter', Arial, sans-serif;
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                background: url('/static/bg.jpg') no-repeat center center fixed;
                background-size: cover;
            }
            body::before {
                content: '';
                position: fixed;
                inset: 0;
                background: rgba(10, 15, 20, 0.75);
                z-index: 0;
            }
            .login-container {
                position: relative;
                z-index: 1;
                background: rgba(15, 25, 35, 0.88);
                backdrop-filter: blur(16px);
                -webkit-backdrop-filter: blur(16px);
                padding: 45px 40px;
                border-radius: 16px;
                border: 1px solid rgba(0, 200, 150, 0.2);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
                width: 380px;
            }
            h2 {
                text-align: center;
                color: #00e6a0;
                font-size: 1.5rem;
                margin-bottom: 25px;
            }
            input {
                width: 100%;
                padding: 12px 14px;
                margin: 8px 0;
                border: 1px solid rgba(255,255,255,0.15);
                border-radius: 8px;
                background: rgba(255,255,255,0.07);
                color: #fff;
                font-size: 15px;
                font-family: 'Inter', sans-serif;
                transition: border-color 0.2s;
            }
            input::placeholder { color: rgba(255,255,255,0.4); }
            input:focus {
                outline: none;
                border-color: #00c896;
                background: rgba(255,255,255,0.1);
            }
            button {
                width: 100%;
                padding: 13px;
                margin-top: 18px;
                background: linear-gradient(135deg, #00c896, #00a67d);
                color: white;
                border: none;
                border-radius: 8px;
                cursor: pointer;
                font-size: 16px;
                font-weight: 600;
                font-family: 'Inter', sans-serif;
                transition: transform 0.15s, box-shadow 0.2s;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0, 200, 150, 0.3);
            }
            .message {
                margin-top: 15px;
                padding: 12px;
                border-radius: 8px;
                display: none;
                font-size: 14px;
                text-align: center;
            }
            .success {
                background: rgba(0, 200, 150, 0.15);
                color: #00e6a0;
                border: 1px solid rgba(0, 200, 150, 0.3);
            }
            .error {
                background: rgba(231, 76, 60, 0.15);
                color: #ff6b6b;
                border: 1px solid rgba(231, 76, 60, 0.3);
            }
            .back-link {
                display: block;
                text-align: center;
                margin-top: 20px;
                color: rgba(255,255,255,0.5);
                text-decoration: none;
                font-size: 14px;
                transition: color 0.2s;
            }
            .back-link:hover { color: #00e6a0; }
        </style>
    </head>
    <body>
        <div class="login-container">
            <h2>🔐 Inspector Login</h2>
            <form id="loginForm">
                <input type="text" id="username" placeholder="Username" required>
                <input type="password" id="password" placeholder="Password" required>
                <button type="submit">Log In</button>
            </form>
            <div id="message" class="message"></div>
            <a href="/" class="back-link">← Back to Home</a>
        </div>
        <script>
            document.getElementById('loginForm').addEventListener('submit', async (e) => {
                e.preventDefault();
                const username = document.getElementById('username').value;
                const password = document.getElementById('password').value;
                const formData = new URLSearchParams();
                formData.append('username', username);
                formData.append('password', password);

                try {
                    const response = await fetch('/login', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
                        body: formData
                    });
                    const data = await response.json();
                    const messageDiv = document.getElementById('message');

                    if (response.ok) {
                        messageDiv.className = 'message success';
                        messageDiv.style.display = 'block';
                        messageDiv.textContent = '✅ Login successful! Redirecting...';
                        localStorage.setItem('session_id', data.session_id);
                        setTimeout(() => { window.location.href = '/upload-page'; }, 1500);
                    } else {
                        messageDiv.className = 'message error';
                        messageDiv.style.display = 'block';
                        messageDiv.textContent = '❌ ' + data.detail;
                    }
                } catch (error) {
                    const messageDiv = document.getElementById('message');
                    messageDiv.className = 'message error';
                    messageDiv.style.display = 'block';
                    messageDiv.textContent = 'Connection error: ' + error.message;
                }
            });
        </script>
    </body>
    </html>
    """
    return html_content

@app.post("/login")
async def login(username: str = Form(...), password:str = Form(...)):
    """
    Login endpoint - validates username and password
    Parameters: username and password from the form
    returns: JSON file with session ID
    """
    # check if username exist and password matches
    if username not in VALID_USERS or VALID_USERS[username] != password:
        raise HTTPException(status_code = 401, detail="Invalid username or password")

    # Create New session
    session_id = generate_session_id()
    active_sessions[session_id] = username
    
    return {
        "message": "Login Successful",
        "session_id": session_id,
        "username": username
    }

@app.get("/upload-page",response_class=HTMLResponse)
async def upload_page():
    """ 
    Upload page where users can upload images for detections
    """
    html_content = """
    <!DOCTYPE html>
    <html>
        <head>
            <title>PCB Inspector - Defect Detection</title>
            <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap" rel="stylesheet">
            <style>
                * { box-sizing: border-box; margin: 0; padding: 0; }
                body {
                    font-family: 'Inter', Arial, sans-serif;
                    min-height: 100vh;
                    background: url('/static/bg.jpg') no-repeat center center fixed;
                    background-size: cover;
                    padding: 20px;
                }
                body::before {
                    content: '';
                    position: fixed;
                    inset: 0;
                    background: rgba(10, 15, 20, 0.80);
                    z-index: 0;
                }
                .container {
                    position: relative;
                    z-index: 1;
                    max-width: 95vw;
                    margin: 0 auto;
                    background: rgba(15, 25, 35, 0.88);
                    backdrop-filter: blur(12px);
                    -webkit-backdrop-filter: blur(12px);
                    padding: 30px;
                    border-radius: 16px;
                    border: 1px solid rgba(0, 200, 150, 0.15);
                    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
                }
                h1 {
                    text-align: center;
                    color: #00e6a0;
                    margin-bottom: 5px;
                    font-size: 1.6rem;
                }
                .page-subtitle {
                    text-align: center;
                    color: rgba(255,255,255,0.5);
                    font-size: 0.85rem;
                    margin-bottom: 20px;
                }
                .logout-btn {
                    position: absolute;
                    top: 20px;
                    right: 25px;
                    padding: 8px 18px;
                    background: rgba(231, 76, 60, 0.8);
                    color: white;
                    border: none;
                    border-radius: 6px;
                    cursor: pointer;
                    font-size: 13px;
                    font-family: 'Inter', sans-serif;
                    transition: background 0.2s;
                }
                .logout-btn:hover { background: #e74c3c; }
                .upload-area {
                    text-align: center;
                    padding: 35px;
                    border: 2px dashed rgba(0, 200, 150, 0.3);
                    border-radius: 12px;
                    margin: 20px auto;
                    max-width: 600px;
                    background: rgba(0, 200, 150, 0.04);
                    transition: border-color 0.2s;
                }
                .upload-area:hover { border-color: rgba(0, 200, 150, 0.5); }
                .upload-area p { color: rgba(255,255,255,0.6); margin-bottom: 12px; }
                #fileInput { display: none; }
                .upload-btn {
                    display: inline-block;
                    padding: 12px 30px;
                    background: linear-gradient(135deg, #00c896, #00a67d);
                    color: white;
                    border: none;
                    border-radius: 8px;
                    cursor: pointer;
                    font-size: 15px;
                    font-weight: 600;
                    font-family: 'Inter', sans-serif;
                    transition: transform 0.15s, box-shadow 0.2s;
                }
                .upload-btn:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 6px 20px rgba(0, 200, 150, 0.3);
                }
                .preview {
                    display: none;
                    max-width: 350px;
                    max-height: 250px;
                    margin: 15px auto;
                    border-radius: 8px;
                    border: 1px solid rgba(0,200,150,0.2);
                }
                .results {
                    display: none;
                    margin-top: 25px;
                    padding: 25px;
                    background: rgba(0, 0, 0, 0.25);
                    border-radius: 12px;
                    border: 1px solid rgba(0,200,150,0.1);
                }
                .results h3 {
                    text-align: center;
                    color: #00e6a0;
                    margin-bottom: 10px;
                    font-size: 1.3rem;
                }
                .results p { color: rgba(255,255,255,0.8); margin: 4px 0; }
                .results strong { color: #00e6a0; }
                .side-by-side {
                    display: flex;
                    gap: 20px;
                    justify-content: center;
                    align-items: flex-start;
                    margin: 20px 0;
                }
                .side-by-side .img-panel {
                    flex: 1;
                    text-align: center;
                }
                .side-by-side .img-panel h4 {
                    margin-bottom: 10px;
                    color: rgba(255,255,255,0.7);
                    font-size: 1rem;
                }
                .side-by-side .img-panel img {
                    width: 100%;
                    max-height: 80vh;
                    object-fit: contain;
                    border-radius: 8px;
                    border: 1px solid rgba(0,200,150,0.2);
                    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.3);
                    cursor: zoom-in;
                    transition: transform 0.2s;
                }
                .side-by-side .img-panel img:hover {
                    transform: scale(1.02);
                }
                .defect-item {
                    background: rgba(255,255,255,0.05);
                    padding: 14px 16px;
                    margin: 8px 0;
                    border-radius: 8px;
                    border-left: 4px solid #00c896;
                    color: rgba(255,255,255,0.85);
                }
                .defect-item strong { color: #00e6a0; }
                .defect-details-title {
                    color: rgba(255,255,255,0.7);
                    margin-top: 20px;
                    margin-bottom: 8px;
                }
                /* Fullscreen overlay for image zoom */
                .overlay {
                    display: none;
                    position: fixed;
                    inset: 0;
                    z-index: 9999;
                    background: rgba(0,0,0,0.92);
                    justify-content: center;
                    align-items: center;
                    cursor: zoom-out;
                }
                .overlay img {
                    max-width: 95vw;
                    max-height: 95vh;
                    object-fit: contain;
                    border-radius: 4px;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <button class="logout-btn" onclick="logout()">Logout</button>
                <h1>🔬 Upload PCB Image for Inspection</h1>
                <p class="page-subtitle">AI-powered defect detection • Click any result image to zoom</p>

                <div class="upload-area">
                    <p>Select a PCB image for defect analysis</p>
                    <input type="file" id="fileInput" accept="image/*" onchange="handleFileSelect(event)">
                    <label for="fileInput" class="upload-btn">📂 Choose Image</label>
                    <p id="fileName" style="margin-top: 10px; color: rgba(255,255,255,0.5);"></p>
                </div>

                <img id="preview" class="preview" alt="Preview">
                <div style="text-align:center;">
                    <button id="detect-btn" class="upload-btn" onclick="detectDefects()" style="display: none; margin: 20px auto;">
                        🔍 Detect Defects
                    </button>
                </div>
                <div id="results" class="results"></div>
            </div>

            <!-- Fullscreen zoom overlay -->
            <div class="overlay" id="zoomOverlay" onclick="this.style.display='none'">
                <img id="zoomImg" src="" alt="Zoomed view">
            </div>
            
            <script>
                let selectedFile = null;

                function handleFileSelect(event) {
                    selectedFile = event.target.files[0];
                    document.getElementById('fileName').textContent = 'Selected: ' + selectedFile.name;

                    const preview = document.getElementById('preview');
                    preview.src = URL.createObjectURL(selectedFile);
                    preview.style.display = 'block';

                    document.getElementById('detect-btn').style.display = 'inline-block';
                    document.getElementById('results').style.display = 'none';
                }

                function zoomImage(src) {
                    document.getElementById('zoomImg').src = src;
                    document.getElementById('zoomOverlay').style.display = 'flex';
                }
                
                async function detectDefects() {
                    const session_id = localStorage.getItem('session_id');
                    if (!session_id) {
                        alert('Please login first');
                        window.location.href = '/login-page';
                        return;
                    }

                    if (!selectedFile) {
                        alert('Please select an image first!');
                        return;
                    }

                    const formData = new FormData();
                    formData.append('file', selectedFile);
                    formData.append('session_id', session_id);

                    try {
                        document.getElementById('results').innerHTML = '<p style="text-align:center; color: #00e6a0;">⏳ Running inference... Please wait.</p>';
                        document.getElementById('results').style.display = 'block';

                        const response = await fetch('/predict', {
                            method: 'POST',
                            body: formData
                        });

                        const data = await response.json();

                        if (response.ok) {
                            displayResults(data);
                        } else {
                            document.getElementById('results').innerHTML = '<p style="color: #ff6b6b;">Error: ' + data.detail + '</p>';
                        }
                    } catch (error) {
                        document.getElementById('results').innerHTML = '<p style="color: #ff6b6b;">Connection error: ' + error.message + '</p>';
                    }
                }

                function displayResults(data) {
                    const resultDiv = document.getElementById('results');
                    let html = '<h3>🔎 Detection Results</h3>';
                    html += '<p><strong>Image:</strong> ' + data.filename + '</p>';
                    html += '<p><strong>Defects found:</strong> ' + data.num_defects + '</p>';

                    // Side-by-side: Original vs Annotated (LARGE for inspector review)
                    html += '<div class="side-by-side">';
                    if (data.original_image) {
                        html += '<div class="img-panel">';
                        html += '<h4>Original Image</h4>';
                        html += '<img src="data:image/png;base64,' + data.original_image + '" onclick="zoomImage(this.src)" title="Click to zoom" />';
                        html += '</div>';
                    }
                    if (data.annotated_image) {
                        html += '<div class="img-panel">';
                        html += '<h4>Detected Defects</h4>';
                        html += '<img src="data:image/png;base64,' + data.annotated_image + '" onclick="zoomImage(this.src)" title="Click to zoom" />';
                        html += '</div>';
                    }
                    html += '</div>';

                    if (data.defects.length > 0) {
                        html += '<h4 class="defect-details-title">Defect Details:</h4>';
                        data.defects.forEach((defect, index) => {
                            html += '<div class="defect-item" style="border-left-color:' + (defect.color || '#00c896') + ';">';
                            html += '<strong>Defect ' + (index + 1) + ':</strong> ' + defect["class"] + '<br>';
                            html += '<strong>Confidence:</strong> ' + (defect.confidence * 100).toFixed(2) + '%<br>';
                            html += '<strong>Bounding Box:</strong> [' + defect.bbox.map(v => v.toFixed(1)).join(', ') + ']';
                            html += '</div>';
                        });
                    } else {
                        html += '<p style="color:#00e6a0; text-align:center; margin-top:15px;">✅ No defects detected! Board passed inspection.</p>';
                    }

                    resultDiv.innerHTML = html;
                    resultDiv.style.display = 'block';
                    // Hide the small preview since we now show full results
                    document.getElementById('preview').style.display = 'none';
                }

                function logout() {
                    localStorage.removeItem('session_id');
                    window.location.href = '/login-page';
                }
            </script>
        </body>
    </html>
    """
    return html_content

@app.post("/predict")
async def predict_defects(
    file: UploadFile = File(...),
    session_id: str = Form(...)
):
    """
    Main Prediction End Point
    Args:  uploaded file and sesssion ids
    returns: JSON file detected defect, bounding boxes, and confidence scores
    """
    #verify user is logged in 
    username = verify_session(session_id)

    #check if uploaded file is in image
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try: 
        # Read the image file 
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))

        # Model, processor, DEVICE, idx_to_class, COLORS, THRESHOLD
        # are all loaded at startup (top of file)

        # Encode original image as base64 for side-by-side display
        orig_buf = io.BytesIO()
        image.convert("RGB").save(orig_buf, format="PNG")
        orig_buf.seek(0)
        original_b64 = base64.b64encode(orig_buf.read()).decode('utf-8')

        # Image Pre-processing & Inference
        with torch.no_grad():
            image_rgb = np.array(image.convert("RGB"))
            
            H, W = image_rgb.shape[:2]
            inputs = processor(images=image_rgb, return_tensors="pt")
            outputs = model(
                pixel_values=inputs["pixel_values"].to(DEVICE),
                pixel_mask=inputs["pixel_mask"].to(DEVICE)
            )
            results = processor.post_process_object_detection(
                outputs, threshold=THRESHOLD, target_sizes=torch.tensor([[H, W]], device=DEVICE)
            )[0]

            # Pixel-perfect matplotlib rendering to avoid bbox drift
            dpi = 100
            fig_w = W / dpi
            fig_h = H / dpi
            fig, ax = plt.subplots(1, figsize=(fig_w, fig_h), dpi=dpi)
            ax.imshow(image_rgb)
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)  # Invert y-axis to match image coords
            ax.axis("off")
            fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
            defects = []

            # Scale line width and font size based on image size
            lw = max(2, min(W, H) / 300)
            fontsize = max(8, min(W, H) / 200)

            for box, lbl, score in zip(
                results["boxes"].cpu(), results["labels"].cpu(), results["scores"].cpu()
            ):
                x1, y1, x2, y2 = box.tolist()
                class_name = idx_to_class.get(lbl.item(), f"cls_{lbl.item()}")
                color = COLORS[lbl.item() % len(COLORS)]
                ax.add_patch(patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=lw, edgecolor=color, facecolor="none"
                ))
                ax.text(x1, max(y1 - 4, 0), f"{class_name} {score:.2f}",
                        fontsize=fontsize,
                        color="white",
                        fontweight="bold",
                        bbox=dict(facecolor=color, edgecolor="none",
                                  pad=1.5, alpha=0.85))

                defects.append({
                    "class": class_name,
                    "confidence": float(score),
                    "bbox": [float(x1), float(y1), float(x2), float(y2)],
                    "color": color
                })

            # Save annotated figure to bytes buffer
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=dpi, pad_inches=0)
            buf.seek(0)
            plt.close(fig)
            annotated_b64 = base64.b64encode(buf.read()).decode('utf-8')
            
            # Return JSON with both images + defect details
            return {
                "message": "Inference completed successfully",
                "filename": file.filename,
                "username": username,
                "num_defects": len(defects),
                "defects": defects,
                "original_image": original_b64,
                "annotated_image": annotated_b64
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")
    
        
@app.post("/logout")
async def logout(session_id: str = Form(...)):
    """
    Logout endpoint - remove session , Args: session id 
    """
    if session_id in active_sessions:
        username = active_sessions[session_id]
        del active_sessions[session_id]
        return {"message": f"User: {username} logged out."}
    else:
        raise HTTPException(status_code = 400, detail="Invalid Session")

# Running the application
if __name__ == "__main__":
    """
    This runs the FastAPI server 
    """
    print("=" * 60)
    print("Starting PCB Defect Detection API Server...")
    print("=" * 60)
    print("Server will run at: http://localhost:8000")
    print("API Documentation: http://localhost:8000/docs")
    print("Login page: http://localhost:8000/login-page")
    print("\nTest credentials:")
    print("  Username: student, Password: pcb123")
    print("  Username: admin, Password: admin123")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)