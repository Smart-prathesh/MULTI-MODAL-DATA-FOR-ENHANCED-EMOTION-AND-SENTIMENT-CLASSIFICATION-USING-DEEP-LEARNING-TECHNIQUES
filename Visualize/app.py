import streamlit as st
import sqlite3
import joblib
import speech_recognition as sr
# import moviepy.editor as moviepy
from io import BytesIO
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from tensorflow.keras.models import load_model
import cv2
from PIL import Image
import tempfile
import os 
import mediapipe as mp
from base64 import b64encode
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import pytz
from nltk.stem import WordNetLemmatizer
import re
import warnings
from pyngrok import ngrok
ngrok.kill()  # 🔪 Kills all existing ngrok tunnels and sessions

warnings.filterwarnings('ignore')

# Database setup
import sqlite3

def init_db():
    db_path = r'C:\Users\ASUS\Desktop\Vinitha Project\Visualize\database.db'
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password TEXT,
                    email TEXT)''')
    conn.commit()
    conn.close()

# Register user
def register_user(username, password, email):
    db_path = r'C:\Users\ASUS\Desktop\Vinitha Project\Visualize\database.db'
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (username, password, email) VALUES (?, ?, ?)", (username, password, email))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

# Authenticate user
def authenticate_user(username, password):
    db_path = r'C:\Users\ASUS\Desktop\Vinitha Project\Visualize\database.db'
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
    user = c.fetchone()
    conn.close()
    return user

# Define the model path and load the model
MODEL_PATH = r"C:\Users\ASUS\Desktop\Vinitha Project\Model\text_model.pkl"
Audio_Model = r"C:\Users\ASUS\Desktop\Vinitha Project\Model\audio_model.pkl"

try:
    pipe_svm = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error("Model file not found. Please check the path.")
    pipe_svm = None
except Exception as e:
    st.error(f"Error loading the model: {e}")
    pipe_svm = None

def predict_depression(input_text):
    if pipe_svm is None:
        return "Model not loaded. Prediction is unavailable."
    try:
        prediction = pipe_svm.predict([input_text])
        if prediction == 1:
            return "Depression Detected"
        else:
            return "No Depression"
    except Exception as e:
        return f"An error occurred during prediction: {e}"

from io import BytesIO
from pydub import AudioSegment
def convert_audio_to_wav(audio_bytes):
    try:
        audio = AudioSegment.from_file(BytesIO(audio_bytes))
        audio = audio.set_channels(1).set_frame_rate(16000) 
        output = BytesIO()
        audio.export(output, format="wav")
        output.seek(0)
        return output.read()
    except Exception as e:
        raise ValueError(f"Error converting audio: {e}")

def audio_to_text(audio_bytes):
    recognizer = sr.Recognizer()
    try:
        audio_bytes = convert_audio_to_wav(audio_bytes)

        with sr.AudioFile(BytesIO(audio_bytes)) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)
            return text
    except sr.UnknownValueError:
        return "Could not understand the audio."
    except sr.RequestError as e:
        return f"Speech Recognition service error: {e}"
    except ValueError as e:
        return f"Audio conversion error: {e}"
    except Exception as e:
        return f"Error processing audio: {e}"

# Streamlit Text Analysis Page
def text_analysis_page():
    st.title("Text Depression Detection")
    input_text = st.text_area("Enter Text to Analyze")
    if st.button("Analyze Text"):
        if input_text.strip():
            result = predict_depression(input_text)
            st.success(result)
            st.session_state["results"]["Text"] = 1 if result == "Depression Detected" else 0
        else:
            st.warning("Please enter some text to analyze.")

# Check history for logged-in user
def check_history():
    st.title("Check History")
    if os.path.exists(HISTORY_FILE):
        history = pd.read_csv(HISTORY_FILE)
        user_history = history[history['Name'] == st.session_state.get("username", "Unknown")]
        if not user_history.empty:
            # st.dataframe(user_history)
            st.dataframe(user_history.style.hide(axis="index"))
        else:
            st.warning("No history data available for this user.")
    else:
        st.warning("No history data available.")


# Initialize the database
init_db()

st.set_page_config(page_title="Depression Detection App", layout="centered")

# Session state for login
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None

# Title (default is bold)
st.markdown("<h1 style='text-align: center;'>Emotion & Sentiment Detection</h1>", unsafe_allow_html=True)


# Login Page
def login_page():
    # st.title("Human Emotion and Sentiment detection", layout="Centered", style="bold")
    st.title("Login")
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if authenticate_user(username, password):
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success(f"Welcome, {username}!")
        else:
            st.error("Invalid username or password")

# Register Page
def register_page():
    st.title("Register")
    username = st.text_input("Username")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    confirm_password = st.text_input("Confirm Password", type="password")
    if st.button("Register"):
        if password != confirm_password:
            st.error("Passwords do not match")
        elif register_user(username, password, email):
            st.success("Registration successful! Please login.")
        else:
            st.error("Username already exists")

# Logout functionality
def logout():
    st.session_state.logged_in = False
    st.session_state.username = None
    st.success("You have been logged out")

# Main app navigation
if not st.session_state.logged_in:
    page = st.sidebar.selectbox("Choose a Page", ["Login", "Register"])
    if page == "Login":
        login_page()
    elif page == "Register":
        register_page()
else:
    st.sidebar.title(f"Welcome, {st.session_state.username}")
    if st.sidebar.button("Logout"):
        logout()

    import pandas as pd
    from datetime import datetime

    HISTORY_FILE = r"C:\Users\ASUS\Desktop\Vinitha Project\Visualize\user_history1.csv"

    if not os.path.exists(HISTORY_FILE):
        pd.DataFrame(columns=["Name", "Date", "Time", "Detection Type", "Result", "Sentiment", "Percentage"]).to_csv(HISTORY_FILE, index=False)

    option = st.sidebar.radio(
        "Choose a Page",
        ["Text Analysis", "Audio Analysis", "Video Analysis", "Chatbot", "Check History"]
    )
    find_percentage = st.sidebar.button("Find Percentage")
    if "results" not in st.session_state:
        st.session_state["results"] = {"analysis1": None, "analysis2": None, "analysis3": None}

  
    # Video Analysis Page
    if option == "Video Analysis":
        st.title("Video Depression Detection")
        model = load_model(r'C:\Users\ASUS\Desktop\Vinitha Project\Model\model.h5')

        # Initialize MediaPipe for face mesh
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        my_drawing_specs = mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
        mp_face_mesh = mp.solutions.face_mesh

        def preprocess_frame(frame):
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame)
            frame = frame.resize((224, 224))
            frame_array = np.array(frame)
            frame_array = np.expand_dims(frame_array, axis=0)
            frame_array = frame_array / 255.0
            return frame_array

        def extract_audio_and_transcribe(video_path):
            video = moviepy.VideoFileClip(video_path)
            audio = video.audio
            
            temp_audio_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
            audio.write_audiofile(temp_audio_path, codec='pcm_s16le')
            
            recognizer = sr.Recognizer()
            transcript = ""
            with sr.AudioFile(temp_audio_path) as source:
                audio_data = recognizer.record(source)
                try:
                    transcript = recognizer.recognize_google(audio_data)
                except sr.UnknownValueError:
                    transcript = "Speech recognition could not understand the audio"
                except sr.RequestError:
                    transcript = "Could not request results from speech recognition service"
            
            video.close()
            os.remove(temp_audio_path)
            return transcript

        uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])

        if uploaded_video is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video_file:
                temp_video_file.write(uploaded_video.read())
                temp_video_path = temp_video_file.name

            video = cv2.VideoCapture(temp_video_path)
            st.video(temp_video_path)

            import matplotlib.pyplot as plt

            if st.button("Analyze Video"):
                frame_predictions = []
                processed_video_path = tempfile.NamedTemporaryFile(suffix='.avi', delete=False).name
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                frame_width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
                frame_height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(video.get(cv2.CAP_PROP_FPS))
                out = cv2.VideoWriter(processed_video_path, fourcc, fps, (frame_width, frame_height))

                with mp_face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                ) as face_mesh:
                    while True:
                        ret, frame = video.read()
                        if not ret:
                            break

                        frame_array = preprocess_frame(frame)
                        prediction = model.predict(frame_array, verbose=0)
                        frame_predictions.append(prediction[0][0])

                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        results = face_mesh.process(frame_rgb)

                        if results.multi_face_landmarks:
                            for face_landmarks in results.multi_face_landmarks:
                                mp_drawing.draw_landmarks(
                                    image=frame,
                                    landmark_list=face_landmarks,
                                    connections=mp_face_mesh.FACEMESH_TESSELATION,
                                    landmark_drawing_spec=None,
                                    connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style()
                                )
                                mp_drawing.draw_landmarks(
                                    image=frame,
                                    landmark_list=face_landmarks,
                                    connections=mp_face_mesh.FACEMESH_CONTOURS,
                                    landmark_drawing_spec=None,
                                    connection_drawing_spec=my_drawing_specs
                                )

                        out.write(frame)

                video.release()
                out.release()

                processed_mp4_path = processed_video_path.replace('.avi', '.mp4')
                os.system(f'ffmpeg -i {processed_video_path} -vcodec libx264 -crf 24 {processed_mp4_path}')

                overall_prediction = np.mean(frame_predictions)
                with st.spinner('Transcribing audio...'):
                    transcript = extract_audio_and_transcribe(temp_video_path)

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.video(processed_mp4_path)
                with col2:
                    st.subheader("Converted Text:")
                    st.write(transcript)

                depression_percentage = overall_prediction * 100
                normal_percentage = (1 - overall_prediction) * 100

                fig1, ax1 = plt.subplots()
                bar_width = 0.3
                ax1.bar(["Depression", "Normal"], [depression_percentage, normal_percentage], color=["#87CEFA", "#48D1CC"], width=bar_width)
                ax1.set_title("Depression vs Normal")
                ax1.set_ylabel("Percentage")
                ax1.set_ylim(-1, 110)

                sentiments = ["Positive", "Negative"]
                sentiment_values = [normal_percentage, depression_percentage]

                xtick_positions = [-0.5, 1.5]  
                fig2, ax2 = plt.subplots()
                stem_container = ax2.stem(
                    xtick_positions,
                    sentiment_values,
                    basefmt=" ",        
                    linefmt="green",    
                    markerfmt="go",     
                )

                stem_container.stemlines.set_linewidth(6)  

                plt.setp(stem_container.markerline, markersize=20) 

                ax2.set_xticks(xtick_positions)
                ax2.set_xticklabels(sentiments, ha='center', fontsize=12)  
                ax2.set_xlim(-1, 2)  
                ax2.set_ylim(-4, 120)
                ax2.set_title("Sentiment Analysis")
                ax2.set_ylabel("Percentage")

                col1, col2 = st.columns(2)
                with col1:
                    st.pyplot(fig1)
                with col2:
                    st.pyplot(fig2)

                if overall_prediction > 0.5:
                    st.success("Depression Detected")
                    st.session_state["results"]["Video"] = 1
                else:
                    st.success("No Depression")
                    st.session_state["results"]["Video"] = 0

                os.remove(temp_video_path)
                os.remove(processed_video_path)

    # Audio Analysis Page
    elif option == "Audio Analysis":
        st.title("Audio Depression Detection")
        audio_file = st.file_uploader("Upload an Audio File", type=["wav", "mp3", "m4a"])
        if audio_file is not None:
            st.audio(audio_file)
            if st.button("Analyze Audio"):
                try:
                    audio_bytes = audio_file.read()
                    transcribed_text = audio_to_text(audio_bytes)
                    if "Error" in transcribed_text or "Could not understand" in transcribed_text:
                        st.warning(transcribed_text)
                    else:
                        st.text_area("Transcribed Text", transcribed_text, height=100)
                        result = predict_depression(transcribed_text)
                        st.success(result)
                        st.session_state["results"]["Audio"] = 1 if result == "Depression Detected" else 0
                except Exception as e:
                    st.error(f"An error occurred: {e}")

    # Text Analysis Page
    elif option == "Text Analysis":
        text_analysis_page()

    
    # Chatbot Page
    elif option == "Chatbot":
        st.title("Depression Support Chatbot")

        pipe_lr = joblib.load(r"C:\Users\ASUS\Desktop\Vinitha Project\Model\chatbot_model.joblib")

        # Predefined responses
        predefined_responses = {
            "hi": "Hi buddy! I am the chatbot, how can I help you?",
            "hii": "Hi buddy! I am the chatbot, how can I help you?",
            "hey": "Hi buddy! I am the chatbot, how can I help you?",
            "hello": "Hi buddy! I am the chatbot, how can I help you?",
            "good morning": "Good morning! How can I assist you today? ✨",
            "good afternoon": "Good afternoon! How can I assist you today? ✨",
            "good evening": "Good evening! How can I assist you today? ✨",
            "good night": "Good night…",
            "i love you": "Aww, that's sweet! 😍 I'm here for you whenever you need. How can I make your day better?",
            "i hate you": "I'm here to help no matter how you feel. Let me know if there's anything I can do for you!",
            "i like you": "I like you too! 😍 What's on your mind today?",
            "how are you": "I am fine. What about you?",
        }

        # CSS for custom styling
        st.markdown(
            """
            <style>
            body {
                background-color: #f9f9f9;
                font-family: Arial, sans-serif;
            }
            .message {
                display: flex;
                margin: 10px 0;
            }
            .message.user {
                justify-content: flex-end;
            }
            .message.assistant {
                justify-content: flex-start;
            }
            .message-bubble {
                max-width: 70%;
                padding: 10px;
                border-radius: 15px;
                font-size: 14px;
                line-height: 1.5;
            }
            .message.user .message-bubble {
                background-color: #ffe8f5;
                color: #000000;
            }
            .message.assistant .message-bubble {
                background-color: #fff7fc;
                color: #000000;
            }
            .input-box {
                flex-grow: 1;
                border: none;
                outline: none;
                padding: 10px;
                font-size: 14px;
            }
            .send-button {
                border: none;
                background-color: #4caf50;
                color: white;
                padding: 10px 20px;
                font-size: 14px;
                border-radius: 20px;
                cursor: pointer;
            }
            .send-button:hover {
                background-color: #45a049;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        for message in st.session_state.chat_history:
            role = message["role"]
            content = message["content"]
            role_class = "user" if role == "user" else "assistant"
            st.markdown(
                f'<div class="message {role_class}"><div class="message-bubble">{content}</div></div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="input-container">', unsafe_allow_html=True)
        user_input = st.text_input(
            "", key="input", placeholder="Type your message here...", label_visibility="collapsed"
        )
        if st.button("Send", key="send"):
            if user_input:
                st.session_state.chat_history.append({"role": "user", "content": user_input})

                user_input_lower = user_input.lower().strip()
                if user_input_lower in predefined_responses:
                    response = predefined_responses[user_input_lower]
                else:
                    try:
                        user_input_df = pd.DataFrame({"Cleaned_Question": [user_input]})
                        response = pipe_lr.predict(user_input_df["Cleaned_Question"])[0]
                    except Exception as e:
                        response = f"An error occurred: {e}"

                st.session_state.chat_history.append({"role": "assistant", "content": response})

            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    if find_percentage:
        results = st.session_state["results"]
        
        required_analyses = ["Video", "Audio", "Text"]
        missing_analyses = [analysis for analysis in required_analyses if results.get(analysis) is None]
        
        if missing_analyses:  
            missing_list = ", ".join(missing_analyses)
            st.sidebar.error(f"No valid analysis results available. Please run {missing_list} analysis.")
        else: 
            valid_results = [results[key] for key in required_analyses]
            percentage_detected = (sum(valid_results) / len(required_analyses)) * 100
            status = "Depression" if percentage_detected > 50 else "Normal"
            sentiment = "Negative" if status == "Depression" else "Positive"
            
            india_tz = pytz.timezone('Asia/Kolkata')
            current_time = datetime.now(india_tz).strftime("%I:%M:%S %p")
            
            st.sidebar.markdown(
                f"""
                <h2 style="font-size: 17px;">
                Depression Percentage: {percentage_detected:.2f}%<br>Status: {status}
                </h2>
                """,
                unsafe_allow_html=True,
            )
            
            history_data = pd.DataFrame({
                "Name": [st.session_state.get("username", "Unknown")],
                "Date": [datetime.now().strftime("%Y-%m-%d")],
                "Time": [current_time],
                "Detection Type": ["Overall"],
                "Result": [status],
                "Sentiment": [sentiment],
                "Percentage": [f"{percentage_detected:.2f}%"]
            })
            
            history_data.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
           
    if option == "Check History":
        check_history()
    
    

    
