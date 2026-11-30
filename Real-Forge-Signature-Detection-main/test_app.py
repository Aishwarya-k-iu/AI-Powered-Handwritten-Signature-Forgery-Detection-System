#!/usr/bin/env python3
"""
Simple test script to check if the Flask app is working correctly.
"""

import requests
import os

def test_flask_app():
    """Test the Flask app endpoints"""
    
    base_url = "http://127.0.0.1:5001"
    
    try:
        # Test the main page
        print("Testing main page...")
        response = requests.get(base_url)
        print(f"Status Code: {response.status_code}")
        print(f"Response length: {len(response.text)}")
        
        # Test the predict endpoint without file
        print("\nTesting predict endpoint...")
        response = requests.post(f"{base_url}/predict")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.text}")
        
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to Flask app. Make sure it's running on http://127.0.0.1:5001")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_flask_app()



