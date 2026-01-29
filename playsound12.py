import os
import sys
import time
from playsound import playsound

def test_playsound():
    """Test playsound functionality with different scenarios"""
    print("\n=== Playsound Tester ===\n")
    
    # Test files (try different formats)
    test_files = [
        ('Windows System Sound', r'C:\Windows\Media\chimes.wav'),  # Built-in Windows sound
        ('Local WAV File', 'test.wav'),  # Should be in same directory
        ('Local MP3 File', 'test.mp3'),   # Should be in same directory
        ('Absolute Path', os.path.abspath('test.wav'))  # Absolute path test
    ]
    
    for name, filepath in test_files:
        print(f"\nTesting: {name} ({filepath})")
        
        # Check if file exists
        if not os.path.exists(filepath):
            print(f"⚠️ File not found: {filepath}")
            continue
        
        # Try playing with basic playsound
        try:
            print(f"▶️ Attempting to play {filepath}...")
            start_time = time.time()
            playsound(filepath)
            duration = time.time() - start_time
            print(f"✅ Success! Played for {duration:.2f} seconds")
        except Exception as e:
            print(f"❌ Failed to play: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            
            # Additional diagnostics for Windows
            if sys.platform == 'win32':
                print("\nWindows-specific diagnostics:")
                try:
                    import winsound
                    print("Testing winsound as alternative...")
                    winsound.PlaySound(filepath, winsound.SND_FILENAME)
                    print("✅ winsound worked!")
                except Exception as we:
                    print(f"❌ winsound also failed: {we}")

if __name__ == '__main__':
    # Create a test sound file if none exists
    if not os.path.exists('test.wav'):
        try:
            import winsound
            print("Generating test.wav...")
            winsound.Beep(1000, 500)  # Fallback if we can't create file
        except:
            pass
    
    test_playsound()
    
    print("\n=== Testing Complete ===")
    print("\nRecommendations:")
    print("- Use WAV format for best compatibility")
    print("- Place audio files in the same directory as your script")
    print("- For Windows, try 'winsound' if playsound fails")
    print("- For cross-platform, consider 'simpleaudio' or 'pygame'")