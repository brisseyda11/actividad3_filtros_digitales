import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, freqz

# --------------------------
# 1. Configuración general
# --------------------------
fs = 1000  # Frecuencia de muestreo (Hz)
t = np.arange(0, 1, 1/fs)  # Vector de tiempo 1 segundo

# --------------------------
# 2. Señal de prueba
# --------------------------
# Señal compuesta de 50Hz y 150Hz + ruido blanco
signal = np.sin(2*np.pi*50*t) + np.sin(2*np.pi*150*t)
noise = 0.5 * np.random.randn(len(t))
signal_noisy = signal + noise

# Graficar señal original con ruido
plt.figure(figsize=(10,4))
plt.plot(t, signal_noisy, label='Señal con ruido')
plt.title('Señal de prueba con ruido')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.legend()
plt.grid(True)
plt.show()

# --------------------------
# 3. Función para diseñar y aplicar filtro
# --------------------------
def aplicar_filtro(tipo, fc1, fc2=None, orden=4):
    if tipo == 'low':
        b, a = butter(orden, fc1/(fs/2), btype='low')
    elif tipo == 'high':
        b, a = butter(orden, fc1/(fs/2), btype='high')
    elif tipo == 'band':
        b, a = butter(orden, [fc1/(fs/2), fc2/(fs/2)], btype='band')
    else:
        raise ValueError("Tipo de filtro no válido")
    filtered = filtfilt(b, a, signal_noisy)
    w, h = freqz(b, a, fs=fs)
    return filtered, w, abs(h)

# --------------------------
# 4. Filtro Pasa Bajos
# --------------------------
fc_low = 100  # Hz
signal_low, w_low, h_low = aplicar_filtro('low', fc_low)

plt.figure(figsize=(10,4))
plt.plot(t, signal_noisy, label='Original')
plt.plot(t, signal_low, label='Filtrada Pasa Bajos', linestyle='--')
plt.title('Filtro Pasa Bajos')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10,4))
plt.plot(w_low, h_low)
plt.title('Respuesta en frecuencia - Pasa Bajos')
plt.xlabel('Frecuencia [Hz]')
plt.ylabel('Magnitud')
plt.grid(True)
plt.show()

# --------------------------
# 5. Filtro Pasa Altos
# --------------------------
fc_high = 100  # Hz
signal_high, w_high, h_high = aplicar_filtro('high', fc_high)

plt.figure(figsize=(10,4))
plt.plot(t, signal_noisy, label='Original')
plt.plot(t, signal_high, label='Filtrada Pasa Altos', linestyle='--')
plt.title('Filtro Pasa Altos')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10,4))
plt.plot(w_high, h_high)
plt.title('Respuesta en frecuencia - Pasa Altos')
plt.xlabel('Frecuencia [Hz]')
plt.ylabel('Magnitud')
plt.grid(True)
plt.show()

# --------------------------
# 6. Filtro Pasa Banda
# --------------------------
fc1_band = 40  # Hz
fc2_band = 120 # Hz
signal_band, w_band, h_band = aplicar_filtro('band', fc1_band, fc2_band)

plt.figure(figsize=(10,4))
plt.plot(t, signal_noisy, label='Original')
plt.plot(t, signal_band, label='Filtrada Pasa Banda', linestyle='--')
plt.title('Filtro Pasa Banda')
plt.xlabel('Tiempo [s]')
plt.ylabel('Amplitud')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10,4))
plt.plot(w_band, h_band)
plt.title('Respuesta en frecuencia - Pasa Banda')
plt.xlabel('Frecuencia [Hz]')
plt.ylabel('Magnitud')
plt.grid(True)
plt.show()
