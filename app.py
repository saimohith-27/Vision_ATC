import streamlit as st
import base64
import requests
import json
import time
import os # Included for robust secrets retrieval checks
from dotenv import load_dotenv # NEW: Import for loading .env file

# Load environment variables from a .env file (if present).
# This is crucial for local development where a .env file is used.
load_dotenv()

# --- Configuration ---
# ### comment: You can change the model used here, if necessary.
GEMINI_MODEL = "gemini-2.5-flash-preview-05-20"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent" 

# --- Streamlit Application Layout ---
st.set_page_config(page_title="SIH25005 Animal Breed Classifier", layout="wide")
# --- Secure API Key Retrieval ---
# The code attempts to retrieve the API key from Streamlit's secrets manager first.
api_key = os.environ.get("GEMINI_API_KEY")

# try:
#     # 1. Try to get the key from Streamlit secrets (for deployment)
#     api_key = st.secrets["GEMINI_API_KEY"]
# except (KeyError, AttributeError, FileNotFoundError):
#     # 2. If not found in secrets, try the OS environment variable (now populated by load_dotenv or system)
#     api_key = os.environ.get("GEMINI_API_KEY")
 
# --- Utility Functions ---

def image_to_base64(image_file):
    """Converts a Streamlit uploaded file buffer to a base64 string."""
    try:
        # Read the bytes from the uploaded file
        bytes_data = image_file.getvalue()
        # Encode the bytes to base64
        base64_encoded_data = base64.b64encode(bytes_data)
        # Convert bytes to string
        base66_string = base64_encoded_data.decode('utf-8')
        return base66_string
    except Exception as e:
        st.error(f"Error converting image to base64: {e}")
        return None

def call_gemini_api(api_key, base64_image, mime_type):
    """Calls the Gemini API directly with the image and a specific prompt."""
    
    # Define the core system instruction
    system_instruction = ( # ### comment: Edit this system instruction to change the AI's role or output format.
        "You are an expert veterinarian and agricultural classification specialist. "
        "Your sole task is to analyze the provided image of a cow or buffalo. "
        "Identify the specific breed and provide a concise, factual description of that breed, "
        "including key characteristics like origin and typical features. Format the output clearly."
    )

    # Define the user query
    user_query = "Please identify the breed of the animal in this image. State the breed name and provide a summary of its characteristics." # ### comment: Edit this user query if you want to ask the model for additional information (e.g., age, health status).

    # Construct the payload
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": user_query},
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64_image
                        }
                    }
                ]
            }
        ],
        "systemInstruction": {
            "parts": [{"text": system_instruction}]
        }
    }

    headers = {
        "Content-Type": "application/json"
    }

    # Exponential backoff logic for robust API calls
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # Make the API request directly to Google's endpoint
            response = requests.post(f"{API_URL}?key={api_key}", headers=headers, data=json.dumps(payload), timeout=30)
            response.raise_for_status()  # Raises HTTPError for bad responses (4xx or 5xx)
            
            result = response.json()
            
            # Extract the generated text
            generated_text = result.get('candidates', [{}])[0].get('content', {}).get('parts', [{}])[0].get('text', 'Classification result not available.')
            
            return generated_text, None # Success
        
        except requests.exceptions.HTTPError as e:
            if response is not None and response.status_code == 429 and attempt < max_retries - 1:
                # Handle Rate Limit (429)
                delay = 2 ** attempt
                time.sleep(delay)
            elif response is not None and response.status_code == 400:
                if 'Invalid API Key' in response.text or 'API_KEY_INVALID' in response.text:
                    return None, "API Key is invalid or expired. Please check your configuration."
                return None, f"API Error (400 Bad Request): {response.text}"
            else:
                return None, f"An unrecoverable error occurred: {e}"

        except Exception as e:
            return None, f"An unexpected error occurred during API call: {e}"
            
    return None, "Maximum retries reached. Could not complete the API call."



st.markdown("""
    <style>
    /* ### comment: Edit the CSS here to change the look and feel of the Streamlit application */
    .main-header {
        font-size: 32px;
        font-weight: bold;
        color: #4CAF50; /* Green theme for agriculture */
        text-align: center;
        padding-bottom: 10px;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 10px 24px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.2);
    }
    .stFileUploader {
        border: 2px dashed #4CAF50;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        background-color: #f9fff9;
    }
    .result-box {
        background-color: #e8f5e9;
        border-left: 5px solid #4CAF50;
        padding: 15px;
        border-radius: 8px;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🐄 SIH25005 Livestock Breed Classification 🐃</div>', unsafe_allow_html=True)
st.write("Upload an image of a cow or buffalo to instantly classify its breed using Google Gemini's multimodal capabilities. Designed for farmers and veterinarians.")


# Sidebar status and instructions (UPDATED for .env support)
with st.sidebar:
    st.header("Deployment & Key Status")
    st.info("Frontend & Logic: Single Streamlit App")
    
    if not api_key:
        st.error(
            """
            **🔴 Configuration Error: API Key Missing!**
            
            To run this application, the `GEMINI_API_KEY` must be configured securely:
            
            * **For Deployment (Streamlit Cloud):** Set the key as a **Secret** named `GEMINI_API_KEY` in the app settings.
            * **For Local Development (.env file):** Create a file named `.env` in the root directory and add:
              
              `GEMINI_API_KEY="YOUR_KEY"`
            
            *Note: You must install the `python-dotenv` library (`pip install python-dotenv`).*
            """
        )
    else:
        st.success("API Key Loaded Securely.")


# Main Content Area
uploaded_file = st.file_uploader(
    "Upload a Cattle or Buffalo Image (JPG, JPEG, PNG)", 
    type=["jpg", "jpeg", "png"],
    disabled=(not api_key) # Disable if key is missing
)

if uploaded_file and api_key:
    # 1. Display the uploaded image
    st.image(uploaded_file, caption=f"Uploaded Image: {uploaded_file.name}", width=300)
    
    # 2. Add the classification button
    if st.button("Classify Breed"):
        
        with st.spinner("Analyzing image and classifying breed with Gemini..."):
            
            # Convert image to base64
            base64_image = image_to_base64(uploaded_file)
            mime_type = uploaded_file.type

            if base64_image:
                # Call the Gemini API directly
                classification_result, error = call_gemini_api(api_key, base64_image, mime_type)
                
                if error:
                    st.error(f"Classification Failed: {error}")
                elif classification_result:
                    st.markdown('<div class="result-box">', unsafe_allow_html=True)
                    st.subheader("✅ Classification Result")
                    st.markdown(classification_result)
                    st.markdown('</div>', unsafe_allow_html=True)

elif uploaded_file and not api_key:
    st.warning("Cannot proceed with classification. Please set the API key securely to enable the button.")

st.markdown("---")
st.caption("Project SIH25005 Implementation using Streamlit and Gemini API.")
