import subprocess
import numpy as np

testbench = """* Testbench independiente de verificacion
.include filter.cir

VSRC IN_IDEAL 0 DC 1.65 AC 1
RS   IN_IDEAL VIN 1k
RL   VOUT 0 100k

.control
set filetype=ascii
set wr_vecnames
set wr_singlescale

ac dec 100 1 100k
wrdata ac_results.txt vdb(vout)

noise v(vout) VSRC dec 100 10 100k
setplot noise1
wrdata noise_results.txt onoise_spectrum
quit
.endc
.end
"""

with open("tb_run.cir", "w") as f:
    f.write(testbench)

res = subprocess.run(["ngspice", "-b", "tb_run.cir"], capture_output=True, text=True)
if res.returncode != 0:
    raise RuntimeError(f"Error en ngspice:\n{res.stderr}")

# 1. AC
ac_data = np.loadtxt("ac_results.txt", skiprows=1)
freq_ac, gain_db = ac_data[:, 0], ac_data[:, 1]

dc_gain_db = np.interp(1.0, freq_ac, gain_db)
passband_loss = dc_gain_db - np.interp(1e3, freq_ac, gain_db)
stopband_atten = dc_gain_db - np.interp(10e3, freq_ac, gain_db)

# 2. Ruido (onoise_spectrum en ngspice 44 esta en V/sqrt(Hz) -> elevar al cuadrado antes de integrar)
noise_data = np.loadtxt("noise_results.txt", skiprows=1)
freq_n, onoise_v_sqrthz = noise_data[:, 0], noise_data[:, 1]
v_rms_noise = np.sqrt(np.trapezoid(onoise_v_sqrthz**2, freq_n)) * 1e6

print(f"Ganancia DC (1 Hz):      {dc_gain_db:.3f} dB")
print(f"Perdida a 1 kHz (rel):   {passband_loss:.3f} dB  (Limite <= 1.5 dB)")
print(f"Atenuacion a 10 kHz:     {stopband_atten:.3f} dB (Limite >= 30.0 dB)")
print(f"Ruido integrado (uVrms): {v_rms_noise:.3f} uVrms (Limite <= 15.0 uVrms)")

assert passband_loss <= 1.5, "FALLO: Perdida en banda de paso excedida"
assert stopband_atten >= 30.0, "FALLO: Atenuacion en banda de rechazo insuficiente"
assert v_rms_noise <= 15.0, "FALLO: Ruido termico excede 15 uVrms"

print("\n[OK] TODAS LAS VERIFICACIONES FISICAS PASARON.")
