import os
from kiteconnect import KiteConnect
from dotenv import load_dotenv, set_key

# Load existing environment variables
env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
load_dotenv(env_path)

api_key = os.getenv("KITE_API_KEY")
api_secret = os.getenv("KITE_API_SECRET")

if not api_key or not api_secret or "your_" in api_key:
    print("Error: Please set KITE_API_KEY and KITE_API_SECRET in the .env file first.")
    exit(1)

kite = KiteConnect(api_key=api_key)

print(f"\n1. Login URL: {kite.login_url()}")
print("2. Open this URL in your browser, log in to Zerodha, and copy the 'request_token' from the redirected URL.")
request_token = input("3. Paste request_token here: ").strip()

try:
    data = kite.generate_session(request_token, api_secret=api_secret)
    access_token = data["access_token"]
    print(f"\nSuccess! Access Token generated: {access_token}")
    
    # Save to .env
    set_key(env_path, "KITE_ACCESS_TOKEN", access_token)
    print("Updated .env file with the new Access Token.")
    
except Exception as e:
    print(f"Error generating token: {e}")
