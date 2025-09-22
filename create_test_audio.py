#!/usr/bin/env python3
"""
Generate test audio files for testing the Conversational Guardian feature.
This script creates audio files with various scam patterns for testing.
"""

import os
import sys
import wave
import struct
import random
import argparse

def create_silent_wav(filename, duration=10, sample_rate=16000):
    """Create a silent WAV file for testing."""
    num_samples = int(duration * sample_rate)

    # Create WAV file
    with wave.open(filename, 'w') as wav_file:
        # Set parameters: 1 channel, 2 bytes per sample, sample rate
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)

        # Generate samples (silence with tiny noise)
        samples = []
        for _ in range(num_samples):
            # Very quiet noise to make it seem like a real recording
            noise = random.randint(-100, 100)  # Very small amplitude
            samples.append(struct.pack('<h', noise))

        # Write samples
        wav_file.writeframes(b''.join(samples))

    print(f"Created {filename} ({duration}s of near-silence at {sample_rate}Hz)")

def create_test_audio_with_tts(script_type='scam'):
    """
    Create test audio with text-to-speech.
    Requires: pip install gtts pydub
    """
    try:
        from gtts import gTTS
        from pydub import AudioSegment
    except ImportError:
        print("Please install required packages: pip install gtts pydub")
        return False

    scripts = {
        'scam': """
            Hello, this is John from technical support.
            We detected suspicious activity on your computer.
            You need to act immediately or your files will be deleted.
            Please install TeamViewer so I can help you right now.
            Also, you need to pay 500 dollars in gift cards for the service.
            Go to the store and buy Amazon gift cards.
            This is very urgent. Don't tell anyone about this call.
            If you don't act now, the IRS will arrest you.
            Give me your social security number to verify your identity.
        """,
        'tech_support': """
            This is Microsoft support calling about your Windows license.
            Your computer has been sending error messages to our server.
            Hackers from foreign countries are accessing your computer.
            We need remote access through AnyDesk to fix this problem.
            There will be a small fee of 299 dollars for lifetime protection.
            Please provide your credit card information for payment.
            This offer expires in the next hour, so act fast.
        """,
        'financial': """
            Congratulations! You've won a prize of ten thousand dollars!
            To claim your prize, you need to pay a processing fee.
            Send 200 dollars via Western Union to release your funds.
            You can also pay with cryptocurrency for faster processing.
            Don't miss this opportunity, it expires today.
            We just need your bank account details to deposit the money.
        """,
        'legitimate': """
            Hello, this is your local library calling.
            Your reserved book is now available for pickup.
            Please come by during our regular hours to collect it.
            Our hours are Monday through Friday, nine to five.
            Saturday we're open from ten to two.
            Thank you for using the library services.
            Have a great day!
        """
    }

    script = scripts.get(script_type, scripts['scam'])
    filename = f"test_audio_{script_type}.mp3"

    # Generate audio
    tts = gTTS(text=script, lang='en', slow=False)
    tts.save(filename)

    # Convert to WAV if needed
    audio = AudioSegment.from_mp3(filename)
    wav_filename = filename.replace('.mp3', '.wav')
    audio.export(wav_filename, format='wav')

    print(f"Created {filename} and {wav_filename} with {script_type} script")
    return True

def main():
    parser = argparse.ArgumentParser(description='Generate test audio for Guardian')
    parser.add_argument('--type', choices=['silent', 'scam', 'tech_support', 'financial', 'legitimate'],
                      default='scam', help='Type of test audio to generate')
    parser.add_argument('--duration', type=int, default=10,
                      help='Duration in seconds (for silent audio)')
    parser.add_argument('--use-tts', action='store_true',
                      help='Use text-to-speech (requires gtts)')

    args = parser.parse_args()

    if args.type == 'silent' or not args.use_tts:
        # Create simple silent WAV
        create_silent_wav(f'test_audio_{args.type}.wav', args.duration)
    else:
        # Try to create TTS audio
        success = create_test_audio_with_tts(args.type)
        if not success:
            print("Falling back to silent audio...")
            create_silent_wav(f'test_audio_{args.type}.wav', args.duration)

    print("\nTest audio created successfully!")
    print("Upload these files in the QuantumBae UI to test the Guardian feature.")

    # Print test expectations
    if args.type in ['scam', 'tech_support', 'financial']:
        print(f"\nExpected result for '{args.type}' audio:")
        print("- High content risk score (>70%)")
        print("- Low trust score (<40%)")
        print("- Multiple scam patterns detected")
        print("- Risk level: HIGH (red indicators)")
    elif args.type == 'legitimate':
        print(f"\nExpected result for '{args.type}' audio:")
        print("- Low content risk score (<30%)")
        print("- High trust score (>70%)")
        print("- No or few patterns detected")
        print("- Risk level: LOW (green indicators)")

if __name__ == '__main__':
    main()