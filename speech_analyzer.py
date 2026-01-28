import os
import gradio as gr
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
# FIXED IMPORT: Using langchain_core for newer versions
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from transformers import pipeline

# Load environment variables (API Key)
load_dotenv()

#######------------- LLM Initialization -------------#######

print("Initializing Gemini AI...")
# Temperature 0.0 makes the AI strict and factual (no creativity)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.0,
    max_output_tokens=1024
)

#######------------- Helper Functions -------------#######

def remove_non_ascii(text):
    return ''.join(i for i in text if ord(i) < 128)

def product_assistant(ascii_transcript):
    """
    AI Pass 1: Uses Gemini to correct financial terms.
    """
    print("\n--- AI Pass 1: Fixing Terminology ---")
    
    # Strict prompt to just fix text, not chat
    system_prompt = """You are a text editor.
    Correct the financial terms in the text below (e.g., '401k' -> '401(k)').
    Output ONLY the corrected text. Do not add any conversational filler.
    
    Text to fix:
    {transcript}
    """
    
    fix_prompt = PromptTemplate.from_template(system_prompt)
    fix_chain = fix_prompt | llm | StrOutputParser()
    
    corrected_text = fix_chain.invoke({"transcript": ascii_transcript})
    return corrected_text

#######------------- Main Chain Setup -------------#######

# STRICT PROMPT: Forces the AI to use the actual numbers
template = """
You are a strict meeting secretary. 
Generate minutes based EXCLUSIVELY on the transcript provided below.
Do not use placeholders like "[Insert Date]". Use the actual info from the text.

TRANSCRIPT:
{context}

----------------------------------------

INSTRUCTIONS:
1. Key Points: List specific revenue numbers, growth percentages, and project names found in the text.
2. Decisions/Announcements: List specific IPO details or capital ratios mentioned.
3. Task List: List any actionable next steps.

FORMAT:
Meeting Minutes:
- Key Point: [Specific Detail from text]
- Decision: [Specific Detail from text]

Task List:
- [Action Item]
"""

main_prompt = PromptTemplate.from_template(template)

# Define the main processing chain
main_chain = (
    {"context": RunnablePassthrough()}
    | main_prompt
    | llm
    | StrOutputParser()
)

#######------------- Speech-to-Text Pipeline -------------#######

print("Loading Whisper Model...")
# Using 'tiny.en' for speed.
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)

def transcript_audio(audio_file):
    if audio_file is None:
        return "Please upload an audio file.", None

    print(f"\nProcessing audio file: {audio_file}")
    
    # 1. Transcribe Audio
    # We catch errors to ensure the app doesn't crash
    try:
        raw_transcript = pipe(audio_file, batch_size=8)["text"]
        ascii_transcript = remove_non_ascii(raw_transcript)
        print(f"Raw Transcript: {ascii_transcript[:100]}...") # Printing first 100 chars
    except Exception as e:
        return f"Error in transcription: {e}", None

    # 2. Fix Terminology (AI Pass 1)
    adjusted_transcript = product_assistant(ascii_transcript)
    
    # 3. Generate Minutes (AI Pass 2)
    print("--- AI Pass 2: Generating Summary ---")
    result = main_chain.invoke(adjusted_transcript)
    print("Summary Generated!")

    # 4. Save to file
    output_filename = "meeting_minutes_and_tasks.txt"
    with open(output_filename, "w") as file:
        file.write(result)

    return result, output_filename

#######------------- Gradio Interface -------------#######

iface = gr.Interface(
    fn=transcript_audio,
    inputs=gr.Audio(sources="upload", type="filepath", label="Upload Audio"),
    outputs=[
        gr.Textbox(label="Result", lines=15), 
        gr.File(label="Download Report")
    ],
    title="AI Meeting Assistant (Gemini Edition)",
    description="Upload an audio file. The AI will transcribe it and generate specific minutes with financial details."
)

if __name__ == "__main__":
    iface.launch(server_port=5000)