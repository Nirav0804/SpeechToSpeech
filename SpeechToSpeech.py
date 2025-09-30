from flask import Flask, render_template_string, request, Response
from flask_socketio import SocketIO, emit
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from transformers import VitsModel, AutoTokenizer
from deep_translator import GoogleTranslator 
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
import io
import numpy as np
import tempfile
import os
import re # Added for the clean-up function

# --- Backend Application ---

# Use GPU (cuda) with FP16 precision if available, otherwise use CPU with INT8 quantization
device = "cuda" if torch.cuda.is_available() else "cpu"
compute_type = "float16" if device == "cuda" else "int8"
print(f"Using device: {device} with compute type: {compute_type}")

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet') 

# --- Load the STT and TTS models ---

# STT: Gujarati Speech to Gujarati Text - using Faster-Whisper
try:
    stt_model_name = "small" 
    stt_model = WhisperModel(
        stt_model_name, 
        device=device,              
        compute_type=compute_type   
    )
    stt_processor = True 
    print(f"Faster-Whisper '{stt_model_name}' Model loaded successfully on {device} with {compute_type}.")
except Exception as e:
    print(f"Error loading Faster-Whisper STT model: {e}")
    stt_processor = None
    stt_model = None

# TTS: Gujarati Text to Gujarati Speech
try:
    tts_tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-guj")
    tts_model = VitsModel.from_pretrained("facebook/mms-tts-guj").to(device if torch.cuda.is_available() else "cpu")
    print("TTS Model and tokenizer loaded successfully.")
except Exception as e:
    print(f"Error loading TTS model: {e}")
    tts_tokenizer = None
    tts_model = None

# New: Initialize DeepTranslator models
try:
    guj_en_translator = GoogleTranslator(source='gu', target='en')
    en_guj_translator = GoogleTranslator(source='en', target='gu')
    print("DeepTranslator models loaded successfully.")
except Exception as e:
    print(f"Error initializing DeepTranslator: {e}")
    guj_en_translator = None
    en_guj_translator = None

# A dictionary to store audio buffers for each session (client)
session_data = {}
TARGET_SAMPLE_RATE = 16000 # Whisper's required sample rate

# --- VAD PARAMETERS (Microphone input detection) ---
SILENCE_THRESHOLD = 0.003
MIN_SILENCE_DUR = 8000    
MIN_SPEECH_DUR = TARGET_SAMPLE_RATE * 0.5 

# --- LLM FUNCTION Placeholder (for Debug Loop) ---
def get_llm_response(query: str) -> str:
    """SKIPPING LLM CALL: Returns the English query back as the response."""
    return query
# --- END LLM FUNCTION Placeholder ---


# --- START: Simplified Transcription Clean-up Function ---
# This is adapted from your friend's clean_gujarati_transcription logic
def clean_gujarati_transcription_text(text: str) -> str:
    if not text:
        return text
    
    # 1. Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 2. Fix common broken words by joining spaces between likely characters
    # (Simplified regex to join spaces between any two Indic characters)
    text = re.sub(r'([ં-્])\s+([ક-હ])', r'\1\2', text)  
    
    # 3. Final cleanup of spacing
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
# --- END: Simplified Transcription Clean-up Function ---


# --- Flask Routes and SocketIO Handlers ---

@app.route('/')
def index():
    """Renders the single-page HTML application."""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Gujarati Speech App</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/socket.io/4.0.1/socket.io.js"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        body {
            font-family: 'Inter', sans-serif;
            background: #f3f4f6;
        }
    </style>
</head>
<body class="flex items-center justify-center min-h-screen p-4">
    <div class="bg-white p-8 rounded-xl shadow-lg w-full max-w-2xl">
        <h1 class="text-3xl font-bold text-center text-gray-800 mb-6">
            Gujarati Translation Debug Loop (GU -> EN -> GU)
        </h1>
        <p class="text-center text-gray-500 mb-8">
            Speak in Gujarati. The output is translated to English, back to Gujarati, and spoken back.
        </p>

        <div class="flex flex-col items-center justify-center space-y-6">
            <h2 class="text-xl font-semibold text-gray-800">Speech-to-Text</h2>
            <button id="recordButton" class="bg-indigo-600 text-white font-semibold py-3 px-6 rounded-full shadow-lg hover:bg-indigo-700 transition-colors focus:outline-none focus:ring-2 focus:ring-indigo-500 focus:ring-opacity-50">
                Start Recording
            </button>
            <div id="status" class="text-lg font-medium text-gray-700">Ready</div>
        </div>

        <div class="mt-8 bg-gray-100 p-6 rounded-xl border border-gray-200">
            <h2 class="text-xl font-semibold text-gray-800 mb-4">Original (Gujarati - STT Output):</h2>
            <div id="transcriptionOutput" class="text-gray-900 text-base min-h-[50px] overflow-auto">
                <p>Transcription will appear here...</p>
            </div>
            <h3 class="text-lg font-medium text-gray-700 mt-4">Translated to English:</h3>
            <div id="englishTranslationOutput" class="text-gray-900 text-base min-h-[50px] overflow-auto">
                <p>English translation of your speech will appear here...</p>
            </div>
            <h3 class="text-lg font-medium text-gray-700 mt-4">Round-trip Gujarati (TTS Input):</h3>
            <div id="translationOutput" class="text-gray-900 text-base min-h-[50px] overflow-auto">
                <p>The final Gujarati text will be spoken back here.</p>
            </div>
        </div>

        <div class="mt-8 flex flex-col items-center justify-center space-y-6">
            <h2 class="text-xl font-semibold text-gray-800">Text-to-Speech Demo</h2>
            <div class="w-full">
                <textarea id="ttsInput" class="w-full p-3 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-indigo-500" placeholder="Type Gujarati text to convert to speech..."></textarea>
            </div>
            <button id="ttsButton" class="bg-green-600 text-white font-semibold py-3 px-6 rounded-full shadow-lg hover:bg-green-700 transition-colors focus:outline-none focus:ring-2 focus:ring-green-500 focus:ring-opacity-50">
                Synthesize Speech
            </button>
            <div id="ttsStatus" class="text-lg font-medium text-gray-700 hidden">Synthesizing...</div>
        </div>

        <div id="errorBox" class="bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded relative hidden mt-4" role="alert">
            <strong class="font-bold">Error!</strong>
            <span class="block sm:inline" id="errorMessage"></span>
        </div>
    </div>

    <script>
        const recordButton = document.getElementById('recordButton');
        const ttsButton = document.getElementById('ttsButton');
        const ttsInput = document.getElementById('ttsInput');
        const statusElement = document.getElementById('status');
        const ttsStatusElement = document.getElementById('ttsStatus');
        const transcriptionOutput = document.getElementById('transcriptionOutput');
        const englishTranslationOutput = document.getElementById('englishTranslationOutput');
        const translationOutput = document.getElementById('translationOutput');
        const errorBox = document.getElementById('errorBox');
        const errorMessage = document.getElementById('errorMessage');

        let socket;
        let audioContext;
        let scriptProcessor;
        let isRecording = false;
        let ttsAudioQueue = [];
        let isPlaying = false;
        let audioPlayer = new Audio();

        function displayError(message) {
            errorMessage.textContent = message;
            errorBox.classList.remove('hidden');
            statusElement.textContent = 'Error';
        }

        function playNextAudio() {
            if (ttsAudioQueue.length > 0 && !isPlaying) {
                isPlaying = true;
                const audioBlob = ttsAudioQueue.shift();
                const audioUrl = URL.createObjectURL(audioBlob);
                audioPlayer.src = audioUrl;
                audioPlayer.play();
                audioPlayer.onended = () => {
                    isPlaying = false;
                    URL.revokeObjectURL(audioUrl);
                    playNextAudio();
                };
            }
        }

        recordButton.addEventListener('click', async () => {
            if (isRecording) {
                isRecording = false;
                recordButton.textContent = "Start Recording";
                recordButton.classList.remove('bg-red-600', 'hover:bg-red-700');
                recordButton.classList.add('bg-indigo-600', 'hover:bg-indigo-700');
                statusElement.textContent = "Stopping...";
                if (socket) {
                    socket.emit('end_stream');
                    // Stop stream tracks
                    if (audioContext && audioContext.state !== 'closed') {
                        audioContext.close();
                    }
                    if (scriptProcessor) {
                        scriptProcessor.disconnect();
                    }
                }
            } else {
                try {
                    errorBox.classList.add('hidden');
                    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
                    const tracks = stream.getAudioTracks();

                    audioContext = new AudioContext({ sampleRate: 16000 });
                    const source = audioContext.createMediaStreamSource(stream);
                    scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1); 

                    source.connect(scriptProcessor);
                    scriptProcessor.connect(audioContext.destination);

                    // Connect to the local server address
                    socket = io(); 
                    
                    socket.on('connect', () => {
                        console.log('Connected to server via WebSocket');
                        statusElement.textContent = "Recording...";
                        isRecording = true;
                        recordButton.textContent = "Stop Recording";
                        recordButton.classList.remove('bg-indigo-600', 'hover:bg-indigo-700');
                        recordButton.classList.add('bg-red-600', 'hover:bg-red-700');
                        transcriptionOutput.innerHTML = '<p>Listening...</p>';
                        englishTranslationOutput.innerHTML = '<p>Translating...</p>';
                        translationOutput.innerHTML = '<p>Translating back...</p>';

                        scriptProcessor.onaudioprocess = function(event) {
                            if (!isRecording) return;
                            const inputBuffer = event.inputBuffer.getChannelData(0);
                            const float32Array = new Float32Array(inputBuffer); 
                            socket.emit('audio_chunk', float32Array);
                        };
                    });

                    socket.on('transcription', (data) => {
                        console.log('Transcription received:', data);
                        transcriptionOutput.innerHTML = `<p>${data.original_text || '...'}</p>`;
                        englishTranslationOutput.innerHTML = `<p>${data.english_text || '...'}</p>`;
                        translationOutput.innerHTML = `<p>${data.translated_text || '...'}</p>`;
                    });
                    
                    socket.on('tts_response', (data) => {
                        if (data.error) {
                            console.error('TTS Error:', data.error);
                            return;
                        }
                        const audioBlob = new Blob([new Uint8Array(data.audio_data)], { type: 'audio/mpeg' });
                        ttsAudioQueue.push(audioBlob);
                        playNextAudio();
                    });

                    socket.on('disconnect', () => {
                        console.log('Disconnected from server');
                        statusElement.textContent = "Ready";
                        tracks.forEach(track => track.stop()); 
                        if (scriptProcessor) {
                            scriptProcessor.disconnect();
                        }
                        if (audioContext && audioContext.state !== 'closed') {
                            audioContext.close();
                        }
                    });

                    socket.on('connect_error', (err) => {
                        console.error('Connection Error:', err);
                        displayError('Could not connect to the server. Please check the console for details.');
                        tracks.forEach(track => track.stop());
                    });
                    
                } catch (err) {
                    console.error('Microphone access denied:', err);
                    displayError('Microphone access was denied. Please allow microphone permissions in your browser settings.');
                }
            }
        });

        ttsButton.addEventListener('click', async () => {
            const text = ttsInput.value;
            if (text.trim() === '') {
                return;
            }

            ttsButton.disabled = true;
            ttsButton.textContent = "Synthesizing...";
            ttsStatusElement.classList.remove('hidden');

            try {
                const response = await fetch('/tts', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ text: text })
                });

                if (!response.ok) {
                    throw new Error(`HTTP error! status: ${response.status}`);
                }

                const audioBlob = await response.blob();
                const audioUrl = URL.createObjectURL(audioBlob);
                const audio = new Audio(audioUrl);
                audio.play();
                audio.onended = () => {
                    ttsButton.disabled = false;
                    ttsButton.textContent = "Synthesize Speech";
                    ttsStatusElement.classList.add('hidden');
                };

            } catch (error) {
                console.error('TTS failed:', error);
            } finally {
                ttsButton.disabled = false;
                ttsButton.textContent = "Synthesize Speech";
                ttsStatusElement.classList.add('hidden');
            }
        });
    </script>
</body>
</html>
""")

@app.route('/tts', methods=['POST'])
def tts_synthesis():
    """Endpoint for Text-to-Speech synthesis."""
    if tts_tokenizer is None or tts_model is None:
        return {"error": "TTS model not loaded on server."}, 500
        
    data = request.json
    text = data.get('text', '')
    if not text:
        return {"error": "No text provided."}, 400

    try:
        inputs = tts_tokenizer(text, return_tensors="pt").to(device if torch.cuda.is_available() else "cpu")
        
        with torch.no_grad():
            speech_tensor = tts_model(**inputs).waveform
        
        speech_np = speech_tensor.cpu().numpy().squeeze()
        
        buffer = io.BytesIO()
        sf.write(buffer, speech_np, tts_model.config.sampling_rate, format='mp3') 
        buffer.seek(0)
        
        return Response(buffer.read(), mimetype='audio/mpeg')

    except Exception as e:
        print(f"TTS error: {e}")
        return {"error": "An error occurred during TTS synthesis."}, 500

@socketio.on('tts_request')
def handle_tts_request(data):
    """Handles TTS requests from transcription, and sends audio back via WebSocket."""
    session_id = request.sid
    text = data.get('text', '')

    if not text or not tts_tokenizer or not tts_model:
        return
    
    try:
        inputs = tts_tokenizer(text, return_tensors="pt").to(device if torch.cuda.is_available() else "cpu")
        
        with torch.no_grad():
            speech_tensor = tts_model(**inputs).waveform
        
        speech_np = speech_tensor.cpu().numpy().squeeze()
        
        buffer = io.BytesIO()
        sf.write(buffer, speech_np, tts_model.config.sampling_rate, format='mp3')
        buffer.seek(0)
        
        emit('tts_response', {'audio_data': buffer.getvalue()}, room=session_id)

    except Exception as e:
        print(f"TTS error during real-time synthesis for session {session_id}: {e}")
        emit('tts_response', {'error': 'An error occurred during TTS synthesis.'}, room=session_id)


@socketio.on('connect')
def handle_connect():
    """Initializes the audio buffer for the new session."""
    session_id = request.sid
    session_data[session_id] = {
        'buffer': np.array([], dtype=np.float32),
        'silence_count': 0
    }
    print(f"Client connected with session ID: {session_id}")

@socketio.on('audio_chunk')
def handle_audio_chunk(data):
    """Handles incoming raw audio chunks and processes them."""
    session_id = request.sid
    
    if stt_model is None:
        emit('transcription', {'original_text': 'STT model not loaded on server.', 'english_text': '...'}, room=session_id)
        return

    chunk = np.frombuffer(data, dtype=np.float32)
    rms = np.sqrt(np.mean(chunk**2))
    
    is_speech = "SPEECH" if rms > SILENCE_THRESHOLD else "SILENCE"
    if session_data[session_id]['buffer'].size % (4096 * 10) == 0: 
         print(f"[DBG:{session_id[-4:]}] {is_speech:<6} | RMS: {rms:.4f} | Buffer (s): {len(session_data[session_id]['buffer']) / TARGET_SAMPLE_RATE:.2f} | Silence (s): {session_data[session_id]['silence_count'] / TARGET_SAMPLE_RATE:.2f}")

    if rms > SILENCE_THRESHOLD:
        session_data[session_id]['silence_count'] = 0
        session_data[session_id]['buffer'] = np.concatenate((session_data[session_id]['buffer'], chunk))
    else:
        session_data[session_id]['silence_count'] += len(chunk)

    if session_data[session_id]['silence_count'] >= MIN_SILENCE_DUR and len(session_data[session_id]['buffer']) >= MIN_SPEECH_DUR:
        
        temp_audio_file = None
        try:
            audio_input = session_data[session_id]['buffer']
            
            # --- 1. Save buffer to a temporary WAV file ---
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio_input, TARGET_SAMPLE_RATE, format='WAV')
                temp_audio_file = tmp.name
                
            print(f"Processing audio chunk, size: {len(audio_input) / TARGET_SAMPLE_RATE:.2f}s, saved to {temp_audio_file}")
            
            # --- 2. STT: Faster-Whisper Transcription using the file path ---
            # NOTE: Simplified VAD settings applied (matching friend's structure)
            segments, info = stt_model.transcribe(
                temp_audio_file, 
                language="gu",             
                beam_size=5,               
                without_timestamps=True,   
                vad_filter=True, # Rely on Faster-Whisper's robust default VAD
                # Optional advanced settings for context/clarity (can be omitted for simplicity)
                # initial_prompt="આ ગુજરાતી ભાષામાં બોલાયેલું છે।",
                # temperature=0.1
            )
            
            raw_transcription = " ".join([segment.text.strip() for segment in segments if segment.text.strip()]).strip()
            
            if not raw_transcription:
                 raise ValueError("No meaningful transcription obtained.")
                 
            # --- Transliterate to Gujarati script ---
            try:
                gujarati_transcription = transliterate(
                    raw_transcription,
                    sanscript.DEVANAGARI,
                    sanscript.GUJARATI
                )
            except Exception as e:
                print(f"Transliteration failed, using raw output: {e}")
                gujarati_transcription = raw_transcription
                
            # --- APPLY CLEANUP (REMOVES NOISE/ARTIFACTS) ---
            gujarati_transcription = clean_gujarati_transcription_text(gujarati_transcription)

            print(f"Raw STT Output (Devanagari/Mixed): {raw_transcription}")
            print(f"Final STT Output (Gujarati Script): {gujarati_transcription}")

            # --- DEBUG TRANSLATION LOOP ---
            
            # Step 3: Gujarati Text (STT) to English Text (Query)
            # This is the step that should yield PROPER ENGLISH
            if guj_en_translator:
                # The input is CLEAN GUJARATI SCRIPT. This should yield proper English.
                en_translation = guj_en_translator.translate(gujarati_transcription)
            else:
                en_translation = "Translation model not loaded."
            
            print(f"English Query (Proper English): {en_translation}")
            
            # Step 4: LLM STEP SKIPPED (Using placeholder)
            llm_response_en = get_llm_response(en_translation) 
            print(f"English Round-Trip Text: {llm_response_en}")

            # Step 5: English Text (Round-Trip) to Gujarati Text (TTS Input)
            if en_guj_translator:
                gujarati_translation = en_guj_translator.translate(llm_response_en)
            else:
                gujarati_translation = "Translation model not loaded."
                
            print(f"Final Round-Trip Gujarati: {gujarati_translation}")

            # --- END DEBUG TRANSLATION LOOP ---

            # Emit results
            emit('transcription', {
                'original_text': gujarati_transcription,
                'english_text': en_translation,
                'translated_text': gujarati_translation
            }, room=session_id)
            
            # Step 6: TTS of the final Gujarati response
            if gujarati_translation and gujarati_translation.strip():
                handle_tts_request({'text': gujarati_translation})


        except Exception as e:
            if "No meaningful transcription obtained" in str(e):
                 print(f"Skipped processing for session {session_id}: Transcription was empty.")
            else:
                print(f"Transcription/translation/LLM error for session {session_id}: {e}")
                emit('transcription', {
                    'original_text': 'An error occurred.',
                    'english_text': 'Error in translation pipe.',
                    'translated_text': 'કૃપા કરીને ફરીથી પ્રયાસ કરો. (Please try again.)'
                }, room=session_id)
            
        finally:
            # --- 7. IMPORTANT: Delete the temporary file ---
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
                print(f"Deleted temporary file: {temp_audio_file}")
                
            # Reset buffer regardless of success/failure for the next segment
            session_data[session_id]['buffer'] = np.array([], dtype=np.float32)
            session_data[session_id]['silence_count'] = 0
            
    elif session_data[session_id]['silence_count'] >= MIN_SILENCE_DUR and len(session_data[session_id]['buffer']) < MIN_SPEECH_DUR:
        # Clear the buffer if we have silence but not enough meaningful speech
        session_data[session_id]['buffer'] = np.array([], dtype=np.float32)
        session_data[session_id]['silence_count'] = 0
        print("Skipped processing: Too little speech detected.")
    else:
        # Continue to accumulate audio
        pass


@socketio.on('end_stream')
def handle_end_stream():
    """Handles the end of the audio stream and finalizes transcription."""
    session_id = request.sid
    
    if session_id in session_data and len(session_data[session_id]['buffer']) >= MIN_SPEECH_DUR:
        
        temp_audio_file = None
        try:
            audio_input = session_data[session_id]['buffer']
            
            # --- 1. Save buffer to a temporary WAV file ---
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                sf.write(tmp.name, audio_input, TARGET_SAMPLE_RATE, format='WAV')
                temp_audio_file = tmp.name
                
            print(f"Final processing of audio chunk, size: {len(audio_input) / TARGET_SAMPLE_RATE:.2f}s, saved to {temp_audio_file}")

            # --- 2. STT: Faster-Whisper Transcription ---
            segments, info = stt_model.transcribe(
                temp_audio_file, 
                language="gu", 
                beam_size=5,
                without_timestamps=True,
                vad_filter=True
            )
            
            raw_transcription = " ".join([segment.text.strip() for segment in segments if segment.text.strip()]).strip()
            
            if not raw_transcription:
                 raise ValueError("No meaningful transcription obtained.")

            # --- Transliterate to Gujarati script ---
            try:
                gujarati_transcription = transliterate(
                    raw_transcription,
                    sanscript.DEVANAGARI,
                    sanscript.GUJARATI
                )
            except Exception:
                gujarati_transcription = raw_transcription
                 
            # --- APPLY CLEANUP (REMOVES NOISE/ARTIFACTS) ---
            gujarati_transcription = clean_gujarati_transcription_text(gujarati_transcription)
                
            print(f"Final STT Output (Gujarati Script): {gujarati_transcription}")
            
            # --- DEBUG TRANSLATION LOOP ---
            
            # Step 3: Gujarati Text (STT) to English Text (Query)
            if guj_en_translator:
                en_translation = guj_en_translator.translate(gujarati_transcription)
            else:
                en_translation = "Translation model not loaded."
            
            # Step 4: LLM STEP SKIPPED (Using placeholder)
            llm_response_en = get_llm_response(en_translation) 

            # Step 5: English Text (Round-Trip) to Gujarati Text (TTS Input)
            if en_guj_translator:
                gujarati_translation = en_guj_translator.translate(llm_response_en)
            else:
                gujarati_translation = "Translation model not loaded."
                
            # --- END DEBUG TRANSLATION LOOP ---

            emit('transcription', {
                'original_text': gujarati_transcription,
                'english_text': en_translation,
                'translated_text': gujarati_translation
            }, room=session_id)
            
            # Step 6: TTS for the final response
            if gujarati_translation and gujarati_translation.strip():
                handle_tts_request({'text': gujarati_translation})

        except Exception as e:
            if "No meaningful transcription obtained" not in str(e):
                print(f"Final transcription/translation/LLM error for session {session_id}: {e}")
                emit('transcription', {
                    'original_text': 'An error occurred.',
                    'english_text': 'Error in translation pipe.',
                    'translated_text': 'કૃપા કરીને ફરીથી પ્રયાસ કરો. (Please try again.)'
                }, room=session_id)
            else:
                 print(f"Stream ended with no meaningful speech for session {session_id}.")
        finally:
            # --- 7. IMPORTANT: Delete the temporary file ---
            if temp_audio_file and os.path.exists(temp_audio_file):
                os.remove(temp_audio_file)
                print(f"Deleted temporary file: {temp_audio_file}")


    if session_id in session_data:
        del session_data[session_id]
    print(f"Stream ended, buffer for session {session_id} cleared.")

@socketio.on('disconnect')
def handle_disconnect():
    """Cleans up the buffer when a client disconnects."""
    session_id = request.sid
    if session_id in session_data:
        del session_data[session_id]
    print(f"Client disconnected with session ID: {session_id}")

if __name__ == '__main__':
    
    PORT = 5001
    
    # --- START SOCKETIO APP ---
    print("Starting the real-time transcription server...")
    print(f"Please go to http://127.0.0.1:{PORT} in your web browser.")
    socketio.run(app, debug=True, port=PORT, host='127.0.0.1')