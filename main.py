import speech_recognition as sr
from dotenv import load_dotenv
load_dotenv()
import asyncio
from groq import Groq
from groq import AsyncGroq
from openai import OpenAI
from openai import AsyncOpenAI
from openai.helpers import LocalAudioPlayer
import simpleaudio as sa
import wave
import sounddevice as sd
import numpy as np
import io
# client = OpenAI()  
 
client = Groq()
async_client = AsyncGroq()

def play_audio(audio_bytes):
    """Play audio using sounddevice (more reliable than simpleaudio)"""
    try:
        # Parse WAV file
        wav_file = wave.open(io.BytesIO(audio_bytes), 'rb')
        sample_rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        
        # Read audio data
        audio_data = wav_file.readframes(wav_file.getnframes())
        wav_file.close()
        
        # Convert to numpy array
        if sampwidth == 1:
            dtype = np.uint8
        elif sampwidth == 2:
            dtype = np.int16
        elif sampwidth == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported sample width: {sampwidth}")
        
        audio_array = np.frombuffer(audio_data, dtype=dtype)
        
        # Reshape for channels
        if channels > 1:
            audio_array = audio_array.reshape(-1, channels)
        
        # Play and wait for completion
        sd.play(audio_array, sample_rate, blocking=True)
        
    except Exception as e:
        print(f"Playback error: {e}")
        raise
    
async def tts(speech:str):
    try:
        async with async_client.audio.speech.with_streaming_response.create(
            model='playai-tts',
            voice='Chip-PlayAI',
            # instructions='Always speak in cheerfull manner with full of energy',
            input=speech,
            response_format='wav'
        ) as response:
            audio_data = b""
            async for chunk in response.iter_bytes():
                audio_data += chunk

        # return bytes so caller can play after microphone is closed
        return audio_data
    except Exception as e:
        print(f"TTS error: {e}")
        return None

async def process_turn(stt: str, messages: list):
    """Process one conversation turn asynchronously"""
    print(f'You said: {stt}')
    messages.append({"role": "user", "content": stt})
    
    # Use async Groq client
    response = await async_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages
    )
    
    agent_text = response.choices[0].message.content
    print(f'Voice Agent: {agent_text}')
    messages.append({"role": "assistant", "content": agent_text})
    
    # Generate and return audio
    audio_bytes = await tts(speech=agent_text)
    return audio_bytes

async def main_async():
    """Async main function"""
    r = sr.Recognizer()
    SYSTEM_PROMPT = '''You're an expert voice agent.
        You are given the transcript of what a user said. You need to output as if you are a voice agent
        and whatever you speak will be converted back to audio using AI and played back to user.
        Make it short and precise.
        '''
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            # Listen for speech
            print("\nSpeak now...")
            with sr.Microphone() as source:
                r.adjust_for_ambient_noise(source, duration=0.5)
                r.pause_threshold = 2
                audio = r.listen(source)
            
            # Recognize speech
            print("Recognizing...")
            try:
                stt = r.recognize_google(audio)
            except sr.UnknownValueError:
                print("Could not understand audio")
                continue
            except sr.RequestError as e:
                print(f"Recognition service error: {e}")
                continue
            
            # Process and generate response
            audio_bytes = await process_turn(stt, messages)
            
            # Play response
            if audio_bytes:
                play_audio(audio_bytes)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            continue

def main():
    
    asyncio.run(main_async())

if __name__ == "__main__":
    main()
