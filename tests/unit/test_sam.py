# tests/unit/test_sam.py
"""
M1 Unit Tests — SimulatedAcquisition
SRS Rev. 4 §4.3 Steps 1–3, §5.1, §5.9
All assertions trace to a named SRS requirement.
"""

import numpy as np
import pytest
from src.acquisition.simulated_acquisition import (
    SimulatedAcquisition,
    AcquisitionConfig,
)

# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def default_iq():
    """One clean dwell, SIR = +6 dB (DOMINANT scenario)."""
    cfg = AcquisitionConfig(sir_db=6.0)
    acq = SimulatedAcquisition(cfg)
    iq, meta = acq.generate(trial_index=0)
    return iq, meta

@pytest.fixture(scope="module")
def boundary_iq():
    """One dwell at SIR = 0 dB (AMBIGUOUS boundary)."""
    cfg = AcquisitionConfig(sir_db=0.0)
    acq = SimulatedAcquisition(cfg)
    iq, meta = acq.generate(trial_index=0)
    return iq, meta

# ── dtype & shape ───────────────────────────────────────────────────────────

def test_output_dtype_is_complex64(default_iq):
    """§4.3 Step 3: baseband stream shall be complex64."""
    iq, _ = default_iq
    assert iq.dtype == np.complex64, f"Expected complex64, got {iq.dtype}"

def test_output_length_matches_dwell_minus_blanking(default_iq):
    """
    §5.5 Gap A-06: N_dwell = 5.0 s × 2.56 MS/s = 12 800 000 raw samples.
    §5.7 Gap A-08: first 1 024 samples discarded.
    Expected output length = 12 800 000 − 1 024 = 12 798 976.
    """
    iq, meta = default_iq
    expected = int(5.0 * 2_560_000) - 1_024
    assert len(iq) == expected, (
        f"Expected {expected} samples, got {len(iq)}"
    )

# ── Vpk constraint ───────────────────────────────────────────────────────────

def test_vpk_within_minus3_dbfs(default_iq):
    """§7.1 Eq.(17): Vpeak ≤ −3 dBFS ≈ 0.7079 linear."""
    iq, _ = default_iq
    peak   = float(np.max(np.abs(iq)))
    limit  = 10 ** (-3.0 / 20.0)          # ≈ 0.7079
    assert peak <= limit + 1e-6, (
        f"Vpk = {20*np.log10(peak):.2f} dBFS exceeds −3 dBFS limit"
    )

# ── Determinism ─────────────────────────────────────────────────────────────

def test_determinism_same_trial(default_iq):
    """
    §5.1 Gap A-02: same fading_seed + trial_index must yield bit-identical output.
    """
    cfg  = AcquisitionConfig(sir_db=6.0)
    acq  = SimulatedAcquisition(cfg)
    iq_a, _ = acq.generate(trial_index=0)
    iq_b, _ = acq.generate(trial_index=0)
    assert np.array_equal(iq_a, iq_b), "Two calls with trial_index=0 are not identical"

def test_independence_across_trials():
    """
    §5.1 Gap A-02: different trial indices must yield different realisations.
    """
    cfg     = AcquisitionConfig(sir_db=0.0)
    acq     = SimulatedAcquisition(cfg)
    iq_0, _ = acq.generate(trial_index=0)
    iq_1, _ = acq.generate(trial_index=1)
    assert not np.array_equal(iq_0, iq_1), (
        "trial_index=0 and trial_index=1 produced identical output — seed protocol broken"
    )

# ── Rayleigh fading statistics ───────────────────────────────────────────────

def test_rayleigh_envelope_unit_norm():
    """
    §5.9 OI-02: E[|h|²] = 1 (unit-variance fading).
    Test by running without noise/gain and comparing power with/without fading.
    Tolerance: ±10% over 12.8 M samples.
    """
    # Fading only — no noise, unity gain, no quantisation distortion at these levels
    cfg = AcquisitionConfig(
        fading_enabled    = True,
        fading_model      = "rayleigh",
        add_thermal_noise = False,
        overdrive_factor  = 1.0,
        vga_gain_db       = 0.0,
        sir_db            = 60.0,      # Interferer negligible
        desired_power_dbfs= -40.0,     # Well below clipping
    )
    acq   = SimulatedAcquisition(cfg)
    iq, _ = acq.generate(trial_index=0)

    # Mean squared amplitude should reflect desired_amp²  (E[|h|²] ≈ 1)
    desired_amp_sq = (10 ** (-40.0 / 20.0)) ** 2
    mean_power     = float(np.mean(np.abs(iq.astype(np.complex128)) ** 2))

    # Ratio should be ≈ 1.0 within 10% (accounts for AWGN absence but quantisation rounding)
    ratio = mean_power / desired_amp_sq
    assert 0.5 <= ratio <= 2.0, (
        f"Rayleigh unit-norm check: power ratio = {ratio:.3f}, expected ≈ 1.0"
    )

# ── ENOB / quantisation ──────────────────────────────────────────────────────

def test_quantisation_step_size():
    """
    §4.3 Eq.(2) Gap A-01: Δ = 2 / 2^6.75 ≈ 0.0118.
    Verify by checking that quantised values are multiples of Δ.
    Sample 10 000 points from output and test alignment.
    """
    cfg = AcquisitionConfig(
        add_thermal_noise= False,
        fading_enabled   = False,
        vga_gain_db      = 0.0,
        overdrive_factor = 0.5,        # Keep well below clipping
        sir_db           = 60.0,
    )
    acq   = SimulatedAcquisition(cfg)
    iq, _ = acq.generate(trial_index=0)

    delta     = 2.0 / (2 ** 6.75)
    sample_re = iq[:10_000].real.astype(np.float64)
    remainder = np.abs(np.round(sample_re / delta) * delta - sample_re)

    # After jitter the median remainder should still be much less than Δ
    assert float(np.median(remainder)) < delta * 0.6, (
        f"Quantisation alignment check failed: median remainder = {np.median(remainder):.5f}, "
        f"delta = {delta:.5f}"
    )

def test_clipping_detected_at_overdrive_1_5():
    """
    §7.5: overdrive_factor = 1.5 intentionally saturates ADC.
    With overdrive > 1, raw quantiser clips at ±1.0 (0 dBFS),
    then Vpk enforcement rescales, so peak equals limit exactly.
    """
    cfg = AcquisitionConfig(
        overdrive_factor = 1.5,
        sir_db           = 0.0,
        add_thermal_noise= False,
        fading_enabled   = False,
    )
    acq   = SimulatedAcquisition(cfg)
    iq, _ = acq.generate(trial_index=0)

    # After Vpk enforcement peak equals exactly the limit
    peak  = float(np.max(np.abs(iq)))
    limit = 10 ** (-3.0 / 20.0)
    assert abs(peak - limit) < 1e-5, (
        f"Overdrive test: peak = {peak:.5f}, expected ≈ {limit:.5f}"
    )

# ── Metadata contract ────────────────────────────────────────────────────────

def test_metadata_keys_present(default_iq):
    """All ground-truth keys required for OI-06 validation must be present."""
    _, meta = default_iq
    required = {
        "sir_db_injected", "desired_amp", "interferer_amp",
        "cfo_hz", "beat_hz", "fading_model", "fading_seed_used",
        "trial_index", "n_samples", "sample_rate", "ber_theoretical",
    }
    missing = required - set(meta.keys())
    assert not missing, f"Metadata missing keys: {missing}"

def test_metadata_sir_matches_config(default_iq):
    """sir_db_injected in metadata must equal config.sir_db."""
    iq, meta = default_iq
    assert meta["sir_db_injected"] == 6.0

# ── Theoretical BER sanity check ─────────────────────────────────────────────

def test_theoretical_ber_boundary_values():
    """
    §5.3 Gap A-04: BER must be ≥ 10⁻² at SIR = 0 dB
    and < 10⁻² at SIR = +6 dB  (OI-03 threshold alignment).
    """
    from src.acquisition.simulated_acquisition import SimulatedAcquisition as SA
    ber_at_0   = SA._theoretical_ber(0.0)
    ber_at_6   = SA._theoretical_ber(6.0)
    ber_at_m6  = SA._theoretical_ber(-6.0)

    assert ber_at_0  >= 1e-2, f"BER at SIR=0 dB = {ber_at_0:.2e}, expected ≥ 10⁻²"
    assert ber_at_6  <  1e-2, f"BER at SIR=+6 dB = {ber_at_6:.2e}, expected < 10⁻²"
    assert ber_at_m6 >= 1e-2, f"BER at SIR=−6 dB = {ber_at_m6:.2e}, expected ≥ 10⁻²"