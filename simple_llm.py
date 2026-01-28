import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load environment variables to get your GOOGLE_API_KEY
load_dotenv()

# 2. Initialize the Gemini LLM
# We replace WatsonxLLM with ChatGoogleGenerativeAI
# "gemini-1.5-flash" is a fast, capable model perfect for this task.
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5,       # Controls creativity (0.0 = strict, 1.0 = creative)
    max_output_tokens=512  # Limits the response length
)

# 3. Define the question
query = "How to read a book effectively?"
print(f"Asking AI: {query}...\n")

# 4. Invoke the model
# .invoke() sends the text to Google and gets the answer back
response = llm.invoke(query)

# 5. Print the result
# 'response' is an object, so we use .content to get just the text
print("--- Response ---")
print(response.content)