print("Starting debug script...")
try:
    import streamlit
    print("Streamlit imported")
except ImportError as e:
    print(f"Streamlit import failed: {e}")

try:
    import kiteconnect
    print("KiteConnect imported")
except ImportError as e:
    print(f"KiteConnect import failed: {e}")

print("Imports done. Testing interaction...")
print("Done.")
