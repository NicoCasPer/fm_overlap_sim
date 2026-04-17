# src/acquisition/simulated_acquisition.py
"""
Simulated Acquisition Module — Phase 3
SRS Rev. 4 §4.3 Steps 1–3, §5.1, §5.9

Replaces the physical RTL-SDR chain:
  Antenna → Tuner → VGA (fixed) → 8-bit ADC (ENOB 6.75) → USB 2.0
with a deterministic, hardware-free Python generator.

All parameter defaults come directly from SRS §5.9 / config/default.yaml.
No value in this file is hardcoded without a SRS citation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Configuration dataclass (mirrors config/default.yaml §acquisition)
# ---------------------------------------------------------------------------

@dataclass
class AcquisitionConfig:
    """
    Every field maps 1-to-1 to a SRS Rev. 4 §5.9 parameter.
    Defaults are the canonical simulation constants.
    """
    # Sampling & timing
    sample_rate: float          = 2_560_000.0   # ≤ 2.56 MS/s  §4.2.1
    dwell_seconds: float        = 5.0            # T_dwell §5.5 Gap A-06
    center_freq_hz: float       = 98_000_000.0

    # ADC / gain  (§7.1, §7.2, §4.6.2, Gap A-01)
    enob: float                 = 6.75           # Empirical ENOB §4.6.2
    vpk_limit_dbfs: float       = -3.0           # Vpk ≤ −3 dBFS §7.1 Eq.(17)
    vga_gain_db: float          = 30.0           # Fixed VGA §7.2
    overdrive_factor: float     = 1.0            # 1.5 for clipping test §7.5

    # Carrier frequency offset  (§7.3 / §5.9)
    cfo_hz: float               = 100.0          # Static CFO < 200 Hz residual

    # Fading  (OI-02, §5.1, Gap A-02)
    fading_enabled: bool        = True
    fading_model: str           = "rayleigh"     # "rayleigh" | "rician"
    rician_k_db: float          = 6.0            # K-factor OI-02 secondary
    doppler_hz: float           = 3.0            # Pedestrian, 98 MHz, 10 km/h
    fading_n_sinusoids: int     = 8              # Jakes N=8 OI-02
    fading_seed: int            = 42             # Base seed; trial i → 42+i §5.1

    # Noise  (§5.9 thermal noise row)
    noise_figure_db: float      = 6.0            # RTL2832U typical NF
    add_thermal_noise: bool     = True

    # Signal levels
    desired_power_dbfs: float   = -20.0          # Desired carrier before fading
    sir_db: float               = 0.0            # Target SIR at fader output §3.6
    interferer_offset_hz: float = 1_500.0        # Beat injection OI-04 (1–5 kHz)

    # RDS subcarrier  (§5.3, Gap A-04)
    rds_enabled: bool           = True
    rds_nominal_amplitude: float = 0.05

    # Stereo pilot  (§5.6, Gap A-07)
    pilot_amplitude: float      = 0.09           # 9% of peak deviation
    pilot_freq_hz: float        = 19_000.0

    # Tuning blanking  (§5.7, Gap A-08)
    blanking_samples: int       = 1_024          # ≈ 0.4 ms PLL lock time


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class SimulatedAcquisition:
    """
    Generates one dwell of deterministic, RTL-SDR-like complex baseband IQ.

    Pipeline (mirrors SRS §4.4 signal chain):
      1. FM signal synthesis (desired + interferer)
      2. Independent Rayleigh/Rician fading per carrier  (OI-02)
      3. Thermal AWGN injection  (§5.9)
      4. CFO phase ramp  (§7.3)
      5. VGA gain scaling + optional overdrive  (§7.2, §7.5)
      6. 8-bit quantization with ENOB 6.75 + jitter  (Gap A-01)
      7. Vpk ≤ −3 dBFS enforcement  (§7.1)
      8. Tuning blanking (first 1 024 samples discarded)  (Gap A-08)

    Output dtype: complex64
    Output shape: (N_samples,) where N = int(dwell_s × fs) − blanking_samples
    """

    def __init__(self, config: AcquisitionConfig):
        self.cfg = config
        self._n_raw  = int(config.dwell_seconds * config.sample_rate)
        self._t_full = np.arange(self._n_raw, dtype=np.float64) / config.sample_rate

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, trial_index: int = 0) -> Tuple[np.ndarray, dict]:
        """
        Generate one dwell period of simulated IQ data.

        Parameters
        ----------
        trial_index : int
            OI-06 trial number (0-indexed).
            Fading seed = fading_seed + trial_index  (§5.1 Gap A-02).

        Returns
        -------
        iq : np.ndarray, complex64, shape (N_samples,)
            Complex baseband stream.  Vpk ≤ −3 dBFS enforced.
            First `blanking_samples` already discarded.
        metadata : dict
            Ground-truth parameters for validation (SIR, BER, etc.).
        """
        cfg = self.cfg

        # Independent RNG per trial (seed = 42 + i, §5.1)
        rng_desired    = np.random.default_rng(cfg.fading_seed + trial_index)
        rng_interferer = np.random.default_rng(cfg.fading_seed + trial_index + 1_000)
        rng_noise      = np.random.default_rng(cfg.fading_seed + trial_index + 2_000)

        # 1. Synthesise desired and interferer carriers
        desired_amp    = self._dbfs_to_linear(cfg.desired_power_dbfs)
        interferer_amp = self._sir_to_interferer_amp(desired_amp, cfg.sir_db)

        desired    = self._make_fm_signal(
            amplitude    = desired_amp,
            cfo          = cfg.cfo_hz,
            include_pilot= True,
            include_rds  = cfg.rds_enabled,
            rng          = rng_desired,
        )
        interferer = self._make_fm_signal(
            amplitude    = interferer_amp,
            cfo          = cfg.cfo_hz + cfg.interferer_offset_hz,  # beat OI-04
            include_pilot= False,
            include_rds  = False,
            rng          = rng_interferer,
        )

        # 2. Flat Rayleigh/Rician fading (OI-02)
        if cfg.fading_enabled:
            desired    = self._apply_fading(desired,    rng_desired)
            interferer = self._apply_fading(interferer, rng_interferer)

        composite = desired + interferer

        # 3. Thermal AWGN (§5.9)
        if cfg.add_thermal_noise:
            composite += self._make_awgn(rng_noise)

        # 4. CFO phase ramp (§5.9, §7.3)
        composite = self._apply_cfo(composite)

        # 5. VGA gain + overdrive (§7.2, §7.5)
        gain_lin   = 10 ** (cfg.vga_gain_db / 20.0)
        composite *= gain_lin * cfg.overdrive_factor

        # 6. 8-bit quantisation → normalise (Gap A-01, §4.3 Step 3 Eq.3)
        composite = self._quantize(composite, rng_noise)

        # 7. Vpk ≤ −3 dBFS (§7.1 Eq.17)
        composite = self._enforce_vpk(composite)

        # 8. Tuning blanking: discard first 1 024 samples (§5.7, Gap A-08)
        composite = composite[cfg.blanking_samples:]

        metadata = {
            "sir_db_injected"   : cfg.sir_db,
            "desired_amp"       : desired_amp,
            "interferer_amp"    : interferer_amp,
            "cfo_hz"            : cfg.cfo_hz,
            "beat_hz"           : cfg.interferer_offset_hz,
            "fading_model"      : cfg.fading_model,
            "fading_seed_used"  : cfg.fading_seed + trial_index,
            "trial_index"       : trial_index,
            "n_samples"         : len(composite),
            "sample_rate"       : cfg.sample_rate,
            "ber_theoretical"   : self._theoretical_ber(cfg.sir_db),
        }
        return composite.astype(np.complex64), metadata

    # ------------------------------------------------------------------
    # FM signal synthesis
    # ------------------------------------------------------------------

    def _make_fm_signal(
        self,
        amplitude   : float,
        cfo         : float,
        include_pilot: bool,
        include_rds : bool,
        rng         : np.random.Generator,
    ) -> np.ndarray:
        """
        Synthesise a baseband FM-modulated complex carrier.
        Modulating audio: 1 kHz single tone (standard test signal).
        Peak deviation: ±75 kHz  (§2.2).
        Pilot: 9% of peak deviation  (§5.6, Gap A-07).
        RDS: SIR-sigmoid coupled amplitude  (§5.3, Gap A-04).
        """
        t   = self._t_full
        kf  = 75_000.0          # Peak deviation Hz §2.2
        fs  = self.cfg.sample_rate

        # Audio baseband: 1 kHz tone
        audio = np.sin(2 * np.pi * 1_000.0 * t)

        # Stereo pilot at 19 kHz (Gap A-07)
        pilot_mod = np.zeros_like(t)
        if include_pilot:
            pilot_mod = self.cfg.pilot_amplitude * np.sin(
                2 * np.pi * self.cfg.pilot_freq_hz * t
            )

        # RDS BPSK subcarrier at 57 kHz (Gap A-04)
        rds_mod = np.zeros_like(t)
        if include_rds:
            rds_amp   = self._rds_amp_from_sir(self.cfg.sir_db)
            rds_bpsk  = rng.choice(np.array([-1.0, 1.0]), size=len(t))
            rds_mod   = rds_amp * rds_bpsk * np.cos(2 * np.pi * 57_000.0 * t)

        # FM phase integration
        modulating = audio + pilot_mod + rds_mod
        phase      = 2 * np.pi * kf * np.cumsum(modulating) / fs

        # Baseband complex carrier with CFO
        s = amplitude * np.exp(1j * (phase + 2 * np.pi * cfo * t))
        return s

    # ------------------------------------------------------------------
    # Fading channel — Jakes sum-of-sinusoids (OI-02, §5.1)
    # ------------------------------------------------------------------

    def _apply_fading(
        self,
        signal : np.ndarray,
        rng    : np.random.Generator,
    ) -> np.ndarray:
        """
        Flat Rayleigh (primary) or Rician (secondary) fading.
        Jakes model: N=8 sinusoids, E[|h|²]=1 (unit-norm, §5.9).
        Rician LOS phasor: A_LOS = sqrt(K/(K+1))  (§5.9 OI-02).
        """
        cfg = self.cfg
        fd  = cfg.doppler_hz
        N   = cfg.fading_n_sinusoids
        fs  = cfg.sample_rate
        t   = self._t_full

        # Jakes angles and random initial phases
        angles = (2 * np.pi * np.arange(1, N + 1)) / (4 * N + 2)
        phases = rng.uniform(0, 2 * np.pi, size=N)

        h_I = np.zeros(len(t))
        h_Q = np.zeros(len(t))
        for n in range(N):
            h_I += np.cos(2 * np.pi * fd * np.cos(angles[n]) * t + phases[n])
            h_Q += np.sin(2 * np.pi * fd * np.cos(angles[n]) * t + phases[n])

        # Normalise scattered component to unit variance
        h = (h_I + 1j * h_Q) / np.sqrt(N)

        if cfg.fading_model == "rician":
            K_lin = 10 ** (cfg.rician_k_db / 10.0)
            A_los = np.sqrt(K_lin / (K_lin + 1.0))
            h     = A_los + np.sqrt(1.0 / (K_lin + 1.0)) * h

        # Unit-norm normalisation: E[|h|²] = 1  (§5.9)
        h /= np.sqrt(np.mean(np.abs(h) ** 2))

        return signal * h

    # ------------------------------------------------------------------
    # ADC quantisation  (Gap A-01, §4.3 Step 3 Eq.2–3, §4.6.2)
    # ------------------------------------------------------------------

    def _quantize(
        self,
        signal : np.ndarray,
        rng    : np.random.Generator,
    ) -> np.ndarray:
        """
        8-bit quantisation with ENOB = 6.75 bits.
        Step:  Δ = 2 / 2^6.75 ≈ 0.0118  (§4.3 Eq.2)
        Jitter: n_j ~ N(0, (Δ/4)²)       (§4.6.2)
        Order:  quantize → then normalize  (Gap A-01)
        Clipping at ±1.0 observable when overdrive_factor > 1.0  (§7.5)
        """
        delta   = 2.0 / (2 ** self.cfg.enob)           # ≈ 0.0118
        sigma_j = delta / 4.0
        n       = len(signal)

        # Jitter on I and Q independently
        jitter = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * sigma_j

        # Quantise real and imag parts, then clip to ±1.0 (0 dBFS ceiling)
        def _q(x: np.ndarray) -> np.ndarray:
            return np.clip(np.round(x / delta) * delta, -1.0, 1.0)

        return _q(signal.real + jitter.real) + 1j * _q(signal.imag + jitter.imag)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _apply_cfo(self, signal: np.ndarray) -> np.ndarray:
        """Static CFO phase ramp  (§5.9, §7.3)."""
        return signal * np.exp(1j * 2 * np.pi * self.cfg.cfo_hz * self._t_full)

    def _enforce_vpk(self, signal: np.ndarray) -> np.ndarray:
        """
        Scale so that peak amplitude ≤ 10^(vpk_limit_dbfs / 20).
        §7.1 Eq.(17): Vpeak ≤ −3 dBFS ⇒ session accepted.
        """
        limit = 10 ** (self.cfg.vpk_limit_dbfs / 20.0)  # ≈ 0.708
        peak  = np.max(np.abs(signal))
        if peak > limit:
            signal = signal * (limit / peak)
        return signal

    def _make_awgn(self, rng: np.random.Generator) -> np.ndarray:
        """
        Complex AWGN at kTB + NF power level.
        N0 = −174 + NF + 10·log10(BW) dBm  (§5.9)
        With NF=6 dB, BW=2.56 MHz → N0 ≈ −106 dBm.
        """
        bw       = self.cfg.sample_rate
        n0_dbm   = -174.0 + self.cfg.noise_figure_db + 10 * np.log10(bw)
        n0_watts = 10 ** ((n0_dbm - 30.0) / 10.0)
        sigma    = np.sqrt(n0_watts / 2.0)
        n        = self._n_raw
        return (rng.standard_normal(n) + 1j * rng.standard_normal(n)) * sigma

    def _rds_amp_from_sir(self, sir_db: float) -> float:
        """
        SIR-sigmoid RDS subcarrier amplitude coupling  (§5.3, Gap A-04 Eq.12).
        Produces BER ≥ 10⁻² at SIR ≤ 0 dB; BER < 10⁻² at SIR > +3 dB.
        """
        return self.cfg.rds_nominal_amplitude / (1.0 + np.exp(-sir_db / 3.0))

    @staticmethod
    def _sir_to_interferer_amp(desired_amp: float, sir_db: float) -> float:
        """P_interferer = P_desired / SIR_linear."""
        sir_lin = 10 ** (sir_db / 10.0)
        return desired_amp / np.sqrt(sir_lin)

    @staticmethod
    def _dbfs_to_linear(dbfs: float) -> float:
        return 10 ** (dbfs / 20.0)

    @staticmethod
    def _theoretical_ber(sir_db: float) -> float:
        """
        BPSK BER from SNR via Q-function  (§5.3 Gap A-04 Eq.11).
        Ground truth for OI-06 validation.
        """
        from scipy.special import erfc
        snr_lin = max(10 ** (sir_db / 10.0), 1e-9)
        return float(0.5 * erfc(np.sqrt(snr_lin)))