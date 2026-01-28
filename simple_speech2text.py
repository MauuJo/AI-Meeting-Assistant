import torch
from transformers import pipeline
import gradio as gr

print("Loading Whisper model... This might take a moment.")
# Initialize the pipeline ONCE at startup (Optimized)
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)
print("Model loaded successfully!")

# Function to transcribe audio
def transcript_audio(audio_file):
    if audio_file is None:
        return "No audio file uploaded."
    
    print(f"Transcribing file: {audio_file}")
    
    # Transcribe the audio file
    # 'audio_file' comes in as a temporary filepath string
    result = pipe(audio_file, batch_size=8)["text"]
    return result

# Set up Gradio interface
audio_input = gr.Audio(sources="upload", type="filepath", label="Upload Audio File") 
output_text = gr.Textbox(label="Transcription Result")

# Create the interface
iface = gr.Interface(
    fn=transcript_audio, 
    inputs=audio_input, 
    outputs=output_text, 
    title="Audio Transcription App",
    description="Upload a .wav or .mp3 file to transcribe it."
)

# Launch the app
if __name__ == "__main__":
    # Removed '0.0.0.0' which is for cloud servers. 
    # Localhost is safer for Windows.
    iface.launch(server_port=5000)