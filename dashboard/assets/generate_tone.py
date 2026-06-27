import numpy as np
import scipy.io.wavfile as wav
import os

def generate_alert_tone(filename='alert.wav'):
    sr = 44100
    t = np.linspace(0, 0.2, int(sr * 0.2))
    beep = np.sin(2 * np.pi * 880 * t) * 32767 * 0.5
    silence = np.zeros(int(sr * 0.1))
    tone = np.concatenate([beep, silence, beep, silence, beep])
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    wav.write(filename, sr, tone.astype(np.int16))
    print(f"Generated alert tone at {filename}")

if __name__ == '__main__':
    # Save inside assets directory relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    generate_alert_tone(os.path.join(script_dir, 'alert.wav'))
