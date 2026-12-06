import os
from dotenv import load_dotenv

load_dotenv()

print("API Key loaded:", bool(os.getenv("MISTRAL_API_KEY")))