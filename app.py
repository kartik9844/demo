import streamlit as st
import os
from rag_pipeline import RAGPipeline
from dotenv import load_dotenv

# Page config
st.set_page_config(
    page_title="ContentCraft AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* White background */
    .stApp {
        background-color: #FFFFFF;
    }
    
    /* Dark blue headers */
    h1, h2, h3 {
        color: #1F3864 !important;
        font-family: sans-serif;
    }
    
    /* Blue accent buttons */
    .stButton>button {
        background-color: #2E75B6;
        color: white;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
    }
    
    .stButton>button:hover {
        background-color: #1F4E79;
        color: white;
    }
    
    /* Output text areas with light grey background */
    .stTextArea textarea {
        background-color: #F8F9FA;
        color: #333333;
        border: 1px solid #E2E8F0;
        font-family: sans-serif;
    }
</style>
""", unsafe_allow_html=True)

# Load environment to check API key
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Initialise pipeline in session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
    
if 'results' not in st.session_state:
    st.session_state.results = None

pipeline = st.session_state.pipeline

# --- SIDEBAR ---
with st.sidebar:
    st.title("📁 Company Profile")
    
    st.write("First run downloads embedding model (~90MB)")
    
    # Section 1
    st.subheader("Upload Profile")
    uploaded_file = st.file_uploader("Upload your company profile (.txt)", type=["txt"])
    
    if uploaded_file is not None:
        with st.spinner("Embedding profile into ChromaDB..."):
            text = uploaded_file.read().decode("utf-8")
            res = pipeline.load_profile(text, uploaded_file.name)
            if res["status"] == "success":
                st.success(f"✅ Profile loaded! {res['chunks_stored']} chunks stored in ChromaDB")
            else:
                st.error(f"Error loading profile: {res.get('message', 'Unknown error')}")
                
    st.markdown("---")
    
    # Section 2
    st.subheader("Or Use Sample Profile")
    if st.button("Load BVB College Sample Profile"):
        try:
            with st.spinner("Embedding profile into ChromaDB..."):
                with open(os.path.join("sample_profiles", "bvb_college.txt"), "r", encoding="utf-8") as f:
                    text = f.read()
                res = pipeline.load_profile(text, "bvb_college.txt")
                if res["status"] == "success":
                    st.success(f"✅ Profile loaded! {res['chunks_stored']} chunks stored in ChromaDB")
                else:
                    st.error(f"Error loading profile: {res.get('message', 'Unknown error')}")
        except FileNotFoundError:
            st.error("Sample profile not found.")
            
    st.markdown("---")
    
    # Section 3
    is_loaded = pipeline.is_profile_loaded()
    if is_loaded:
        st.markdown("<h4 style='color: green;'>● Profile Ready</h4>", unsafe_allow_html=True)
        with st.expander("Preview stored profile"):
            st.write(pipeline.get_profile_summary())
    else:
        st.markdown("<h4 style='color: red;'>● No Profile Loaded</h4>", unsafe_allow_html=True)

# --- MAIN AREA ---
st.title("ContentCraft AI 🎯")
st.subheader("Personalised Social Media Content Generator powered by LangChain + ChromaDB + Gemini")
st.markdown("---")

if not api_key:
    st.error("⚠️ API key not found. Please check your .env file contains GOOGLE_API_KEY=your_key_here")

# Input section
video_idea = st.text_area(
    "💡 Enter your video idea or topic",
    placeholder="Example: How our students are using AI tools in their final year engineering projects",
    height=120,
    help="Be specific — the more detail you give, the more personalised your content will be"
)

# Generate button
generate_disabled = not is_loaded
if generate_disabled:
    st.warning("Please load a company profile first")

if st.button("🚀 Generate Content", use_container_width=True, disabled=generate_disabled):
    if not api_key:
        st.error("⚠️ API key not found. Please check your .env file contains GOOGLE_API_KEY=your_key_here")
    elif not video_idea.strip():
        st.warning("Please enter a video idea first.")
    else:
        with st.spinner("✨ Generating personalised content using your profile..."):
            results = pipeline.generate_all_content(video_idea)
            
            if "error" in results:
                st.error(f"Error during generation: {results['error']}")
                st.info("If ChromaDB fails, try restarting the app or deleting the chroma_db folder.")
            else:
                st.session_state.results = results

# --- OUTPUT SECTION ---
if st.session_state.results:
    res = st.session_state.results
    
    # Row 1 - YouTube Titles
    st.markdown("### 🎬 YouTube Titles")
    st.markdown("<div style='background-color: #EBF3FB; padding: 15px; border-radius: 5px;'>", unsafe_allow_html=True)
    
    titles_text = res.get("youtube_titles", "")
    # Provide text nicely
    st.write(titles_text)
    # Then provide simple code block for easy copying
    st.code(titles_text, language="text")
    st.markdown("</div><br>", unsafe_allow_html=True)
    
    # Row 2 - YouTube Description
    st.markdown("### 📝 YouTube Description")
    st.markdown("<div style='background-color: #EBF3FB; padding: 15px; border-radius: 5px;'>", unsafe_allow_html=True)
    st.text_area("YouTube Description Content", value=res.get("youtube_description", ""), height=180, disabled=True, label_visibility="collapsed")
    st.markdown("</div><br>", unsafe_allow_html=True)
    
    # Row 3 - Instagram and Facebook
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 📸 Instagram Caption")
        st.markdown("<div style='background-color: #EBF3FB; padding: 15px; border-radius: 5px;'>", unsafe_allow_html=True)
        st.text_area("Instagram Content", value=res.get("instagram", ""), height=200, disabled=True, label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)
    with col2:
        st.markdown("### 👥 Facebook Caption")
        st.markdown("<div style='background-color: #EBF3FB; padding: 15px; border-radius: 5px;'>", unsafe_allow_html=True)
        st.text_area("Facebook Content", value=res.get("facebook", ""), height=200, disabled=True, label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Bottom bar
    st.markdown("---")
    with st.expander("📋 Copy All Content"):
        all_content = f"🎬 YouTube Titles:\n{res.get('youtube_titles', '')}\n\n"
        all_content += f"📝 YouTube Description:\n{res.get('youtube_description', '')}\n\n"
        all_content += f"📸 Instagram Caption:\n{res.get('instagram', '')}\n\n"
        all_content += f"👥 Facebook Caption:\n{res.get('facebook', '')}"
        st.text_area("All generated content", value=all_content, height=400, label_visibility="collapsed")
