#!/usr/bin/env python3
"""
Quick Gemini API Test

Purpose: Verify your API key works BEFORE running the full RAG demo.

When to use this:
- First time setup ("Does my API key work?")
- Debugging ("Is the issue with Gemini or my RAG code?")
- Learning ("What models are available?")

This is intentionally minimal - no LangChain, no vector stores, just pure API test.
If this works, you know the full demo will work too.
"""

import os

print("Testing Gemini API...\n")

# Check for API key
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    print("ERROR: GOOGLE_API_KEY environment variable not set!")
    print("Run: export GOOGLE_API_KEY='your-key-here'")
    exit(1)

print(f"API Key found: {api_key[:10]}...")

try:
    import google.generativeai as genai
    
    print("\nConfiguring Gemini...")
    genai.configure(api_key=api_key)
    
    # List available models
    print("\nAvailable models:")
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"  - {m.name}")
    
    # Try gemini-2.5-flash (free and fast)
    print("\nTesting with gemini-2.5-flash...")
    model = genai.GenerativeModel('gemini-2.5-flash')
    response = model.generate_content("Say 'Hello, API works!'")
    
    print(f"\n✓ SUCCESS!")
    print(f"Response: {response.text}")
    print(f"\n✓ Gemini API is working correctly!\n")
    
except ImportError:
    print("\nInstalling google-generativeai...")
    import subprocess
    subprocess.run(["pip", "install", "google-generativeai"])
    print("\nPlease run the script again.\n")
    
except Exception as e:
    print(f"\nERROR: {e}")
    print("\nCheck your API key at: https://aistudio.google.com/app/apikey\n")