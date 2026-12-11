import google.generativeai as genai

genai.configure(api_key="YOUR_ACTUAL_GEMINI_API_KEY")
model = genai.GenerativeModel("gemini-1.5-flash")

try:
    response = model.generate_content("Say hello!")
    print("SUCCESS:", response.text)
except Exception as e:
    print("RAW ERROR:", e)   